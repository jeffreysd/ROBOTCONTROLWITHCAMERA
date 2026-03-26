#include "robot/motion_executor.hpp"

#include <algorithm>
#include <utility>

namespace robot {

MotionExecutor::MotionExecutor(const JointSpaceMapper& mapper,
                               const TrajectoryTimeParameterizer& time_parameterizer,
                               MotionQueue& queue)
    : mapper_(mapper),
      time_parameterizer_(time_parameterizer),
      queue_(queue) {
    cfg_ = MotionExecutorConfig();
}

bool MotionExecutor::SetHoldLocked(const QModel& q_model, std::string* error) {
    if (!q_model.allFinite()) {
        if (error) {
            *error = "Hold position contains non-finite values.";
        }
        return false;
    }
    std::string mapper_error;
    if (!mapper_.CheckJointVector(q_model.v, &mapper_error)) {
        if (error) {
            *error = mapper_error;
        }
        return false;
    }
    hold_q_model_ = q_model;
    hold_valid_ = true;
    return true;
}

void MotionExecutor::AbortActiveLocked() {
    has_active_ = false;
    active_ = ActiveMotion();
}

bool MotionExecutor::PrimeNextMotionLocked(MotionExecutorOutput* out, std::string* error) {
    if (has_active_ || !cfg_.autostart_on_tick) {
        return true;
    }

    QueuedTrajectory queued;
    std::string pop_error;
    if (!queue_.TryPopFront(&queued, &pop_error)) {
        return true;
    }

    active_.queued = std::move(queued);
    active_.elapsed_s = 0.0;
    has_active_ = true;
    state_ = MotionExecutorState::Running;
    if (out) {
        out->started_new_motion = true;
        out->active_motion_id = active_.queued.motion_id;
        out->active_label = active_.queued.label;
        out->active_total_time_s = active_.queued.trajectory.total_time_s;
    }
    return true;
}

bool MotionExecutor::CaptureLastCommandLocked(const TimedJointTrajectoryPoint& point,
                                              std::string* error) {
    QHw q_hw;
    std::string mapper_error;
    if (!mapper_.TryModelToHw(point.q_model, &q_hw, &mapper_error)) {
        if (error) {
            *error = mapper_error;
        }
        return false;
    }

    const Eigen::VectorXd q_sign = mapper_.joint_sign();
    const Eigen::VectorXd dq_hw =
        (point.dq_model.size() == q_sign.size()) ? (q_sign.array() * point.dq_model.array()).matrix()
                                                 : point.dq_model;
    const Eigen::VectorXd ddq_hw =
        (point.ddq_model.size() == q_sign.size()) ? (q_sign.array() * point.ddq_model.array()).matrix()
                                                  : point.ddq_model;

    last_q_model_ = point.q_model;
    last_q_hw_ = q_hw;
    last_dq_model_ = point.dq_model;
    last_ddq_model_ = point.ddq_model;
    last_dq_hw_ = dq_hw;
    last_ddq_hw_ = ddq_hw;
    last_command_valid_ = true;
    return true;
}

bool MotionExecutor::FillOutputFromPointLocked(const TimedJointTrajectoryPoint& point,
                                               MotionExecutorOutput* out,
                                               std::string* error) const {
    if (out == nullptr) {
        if (error) {
            *error = "MotionExecutor output pointer is null.";
        }
        return false;
    }

    QHw q_hw;
    std::string mapper_error;
    if (!mapper_.TryModelToHw(point.q_model, &q_hw, &mapper_error)) {
        if (error) {
            *error = mapper_error;
        }
        return false;
    }

    out->command_valid = true;
    out->q_model_cmd = point.q_model;
    out->dq_model_cmd = point.dq_model;
    out->ddq_model_cmd = point.ddq_model;
    out->q_hw_cmd = q_hw;
    const Eigen::VectorXd q_sign = mapper_.joint_sign();
    // Derivatives must follow the same hardware sign convention as position.
    out->dq_hw_cmd =
        (point.dq_model.size() == q_sign.size()) ? (q_sign.array() * point.dq_model.array()).matrix()
                                                 : point.dq_model;
    out->ddq_hw_cmd =
        (point.ddq_model.size() == q_sign.size()) ? (q_sign.array() * point.ddq_model.array()).matrix()
                                                  : point.ddq_model;
    return true;
}

bool MotionExecutor::FillOutputFromHoldLocked(MotionExecutorOutput* out, std::string* error) const {
    if (out == nullptr) {
        if (error) {
            *error = "MotionExecutor output pointer is null.";
        }
        return false;
    }
    if (!hold_valid_) {
        out->command_valid = false;
        return true;
    }

    TimedJointTrajectoryPoint point;
    point.q_model = hold_q_model_;
    point.dq_model = Eigen::VectorXd::Zero(hold_q_model_.size());
    point.ddq_model = Eigen::VectorXd::Zero(hold_q_model_.size());
    return FillOutputFromPointLocked(point, out, error);
}

bool MotionExecutor::Tick(double dt_s,
                          MotionExecutorOutput* out,
                          std::string* error) {
    if (out == nullptr) {
        if (error) {
            *error = "MotionExecutor::Tick output pointer is null.";
        }
        return false;
    }
    *out = MotionExecutorOutput();

    if (!(dt_s >= 0.0)) {
        if (error) {
            *error = "Tick dt_s must be >= 0.";
        }
        out->state = MotionExecutorState::Faulted;
        out->reason = "Tick dt_s must be >= 0.";
        return false;
    }
    if (dt_s > 0.0 && dt_s < cfg_.min_tick_dt_s) {
        dt_s = cfg_.min_tick_dt_s;
    }

    std::lock_guard<std::mutex> lock(mtx_);

    if (state_ == MotionExecutorState::Faulted) {
        out->state = state_;
        out->reason = "MotionExecutor is faulted.";
        return FillOutputFromHoldLocked(out, error);
    }

    std::string local_error;
    if (!PrimeNextMotionLocked(out, &local_error)) {
        state_ = MotionExecutorState::Faulted;
        out->state = state_;
        out->reason = local_error;
        if (error) {
            *error = local_error;
        }
        return false;
    }

    if (!has_active_) {
        state_ = hold_valid_ ? MotionExecutorState::Holding : MotionExecutorState::Idle;
        out->state = state_;
        out->reason = hold_valid_ ? "holding" : "idle";
        out->ok = FillOutputFromHoldLocked(out, error);
        return out->ok;
    }

    const double total_time_s = active_.queued.trajectory.total_time_s;
    const double prev_elapsed_s = active_.elapsed_s;
    const double next_elapsed_s = std::min(active_.elapsed_s + dt_s, total_time_s);
    const bool finishing_now = next_elapsed_s >= total_time_s;
    // Advance then sample to avoid a fixed one-cycle phase lag at every motion start.
    const double eval_time_s = next_elapsed_s;

    TimedJointTrajectoryPoint point;
    std::string eval_error;
    if (!time_parameterizer_.EvaluateAt(active_.queued.trajectory,
                                        eval_time_s,
                                        &point,
                                        &eval_error)) {
        state_ = MotionExecutorState::Faulted;
        out->state = state_;
        out->reason = eval_error;
        if (error) {
            *error = eval_error;
        }
        return false;
    }

    if (!FillOutputFromPointLocked(point, out, &eval_error) ||
        !CaptureLastCommandLocked(point, &eval_error)) {
        state_ = MotionExecutorState::Faulted;
        out->state = state_;
        out->reason = eval_error;
        if (error) {
            *error = eval_error;
        }
        return false;
    }

    out->state = MotionExecutorState::Running;
    out->active_motion_id = active_.queued.motion_id;
    out->active_label = active_.queued.label;
    out->active_time_s = eval_time_s;
    out->active_total_time_s = total_time_s;
    out->reason = "running";
    out->ok = true;

    active_.elapsed_s = next_elapsed_s;
    if (finishing_now) {
        out->finished_motion = true;
        const double consumed_dt_s = std::max(0.0, next_elapsed_s - prev_elapsed_s);
        const double remaining_dt_s = std::max(0.0, dt_s - consumed_dt_s);
        AbortActiveLocked();

        if (cfg_.blend_queue_transitions) {
            if (!PrimeNextMotionLocked(out, &eval_error)) {
                state_ = MotionExecutorState::Faulted;
                out->state = state_;
                out->reason = eval_error;
                if (error) {
                    *error = eval_error;
                }
                return false;
            }
            if (has_active_) {
                const double blend_total_time_s = active_.queued.trajectory.total_time_s;
                const double blend_eval_time_s = std::min(remaining_dt_s, blend_total_time_s);
                TimedJointTrajectoryPoint blend_point;
                if (!time_parameterizer_.EvaluateAt(active_.queued.trajectory,
                                                    blend_eval_time_s,
                                                    &blend_point,
                                                    &eval_error)) {
                    state_ = MotionExecutorState::Faulted;
                    out->state = state_;
                    out->reason = eval_error;
                    if (error) {
                        *error = eval_error;
                    }
                    return false;
                }
                if (!FillOutputFromPointLocked(blend_point, out, &eval_error) ||
                    !CaptureLastCommandLocked(blend_point, &eval_error)) {
                    state_ = MotionExecutorState::Faulted;
                    out->state = state_;
                    out->reason = eval_error;
                    if (error) {
                        *error = eval_error;
                    }
                    return false;
                }
                active_.elapsed_s = blend_eval_time_s;
                state_ = MotionExecutorState::Running;
                out->state = state_;
                out->active_motion_id = active_.queued.motion_id;
                out->active_label = active_.queued.label;
                out->active_time_s = blend_eval_time_s;
                out->active_total_time_s = blend_total_time_s;
                out->reason = "blended_running";
                out->ok = true;
                return true;
            }
        }

        if (cfg_.hold_last_command_after_motion) {
            if (!SetHoldLocked(point.q_model, &eval_error)) {
                state_ = MotionExecutorState::Faulted;
                out->state = state_;
                out->reason = eval_error;
                if (error) {
                    *error = eval_error;
                }
                return false;
            }
            state_ = MotionExecutorState::Holding;
        } else {
            hold_valid_ = false;
            state_ = MotionExecutorState::Idle;
        }
        // Publish the post-finish state on the same tick so downstream logic can
        // apply hold/idle shaping instead of treating this cycle as still running.
        out->state = state_;
        out->active_motion_id = 0;
        out->active_label.clear();
        out->active_time_s = total_time_s;
        out->active_total_time_s = total_time_s;
        out->reason = (state_ == MotionExecutorState::Holding) ? "finished_holding" : "finished_idle";
    }
    return true;
}

bool MotionExecutor::ForceHoldPositionModel(const QModel& q_model,
                                            bool abort_active_motion,
                                            std::string* error) {
    std::lock_guard<std::mutex> lock(mtx_);
    if (abort_active_motion) {
        AbortActiveLocked();
    }
    if (!SetHoldLocked(q_model, error)) {
        state_ = MotionExecutorState::Faulted;
        return false;
    }

    TimedJointTrajectoryPoint point;
    point.q_model = q_model;
    point.dq_model = Eigen::VectorXd::Zero(q_model.size());
    point.ddq_model = Eigen::VectorXd::Zero(q_model.size());
    if (!CaptureLastCommandLocked(point, error)) {
        state_ = MotionExecutorState::Faulted;
        return false;
    }

    state_ = has_active_ ? MotionExecutorState::Running : MotionExecutorState::Holding;
    return true;
}

bool MotionExecutor::ForceHoldPositionHw(const QHw& q_hw,
                                         bool abort_active_motion,
                                         std::string* error) {
    QModel q_model;
    std::string mapper_error;
    if (!mapper_.TryHwToModel(q_hw, &q_model, &mapper_error)) {
        if (error) {
            *error = mapper_error;
        }
        return false;
    }
    return ForceHoldPositionModel(q_model, abort_active_motion, error);
}

bool MotionExecutor::AbortActiveAndHold(std::string* error) {
    std::lock_guard<std::mutex> lock(mtx_);
    AbortActiveLocked();
    if (last_command_valid_) {
        hold_q_model_ = last_q_model_;
        hold_valid_ = true;
        state_ = MotionExecutorState::Holding;
        return true;
    }
    if (hold_valid_) {
        state_ = MotionExecutorState::Holding;
        return true;
    }
    state_ = MotionExecutorState::Idle;
    if (error) {
        *error = "No previous command is available to hold.";
    }
    return true;
}

bool MotionExecutor::ClearFault(std::string* error) {
    std::lock_guard<std::mutex> lock(mtx_);
    if (state_ != MotionExecutorState::Faulted) {
        return true;
    }
    if (hold_valid_) {
        state_ = MotionExecutorState::Holding;
    } else {
        state_ = MotionExecutorState::Idle;
    }
    if (error) {
        error->clear();
    }
    return true;
}

void MotionExecutor::SetConfig(const MotionExecutorConfig& cfg) {
    std::lock_guard<std::mutex> lock(mtx_);
    cfg_ = cfg;
}

MotionExecutorConfig MotionExecutor::config() const {
    std::lock_guard<std::mutex> lock(mtx_);
    return cfg_;
}

MotionExecutorSnapshot MotionExecutor::GetSnapshot() const {
    std::lock_guard<std::mutex> lock(mtx_);
    MotionExecutorSnapshot out;
    out.state = state_;
    out.hold_valid = hold_valid_;
    out.last_command_valid = last_command_valid_;
    out.active_motion_id = has_active_ ? active_.queued.motion_id : 0;
    out.active_label = has_active_ ? active_.queued.label : std::string();
    out.active_time_s = has_active_ ? active_.elapsed_s : 0.0;
    out.active_total_time_s = has_active_ ? active_.queued.trajectory.total_time_s : 0.0;
    out.hold_q_model = hold_q_model_;
    out.last_q_model = last_q_model_;
    out.last_q_hw = last_q_hw_;
    out.pending_queue_size = queue_.Size();
    return out;
}

MotionExecutorState MotionExecutor::state() const {
    std::lock_guard<std::mutex> lock(mtx_);
    return state_;
}

bool MotionExecutor::HasActiveMotion() const {
    std::lock_guard<std::mutex> lock(mtx_);
    return has_active_;
}

}  // namespace robot
