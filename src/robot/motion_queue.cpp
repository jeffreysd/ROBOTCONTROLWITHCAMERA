#include "robot/motion_queue.hpp"

#include <cmath>
#include <exception>
#include <limits>
#include <vector>

namespace robot {
namespace {

double MaxAbsDiff(const std::vector<double>& lhs, const Eigen::VectorXd& rhs) {
    if (lhs.size() != static_cast<std::size_t>(rhs.size())) {
        return std::numeric_limits<double>::infinity();
    }
    double out = 0.0;
    for (std::size_t i = 0; i < lhs.size(); ++i) {
        out = std::max(out, std::abs(lhs[i] - rhs[static_cast<Eigen::Index>(i)]));
    }
    return out;
}

double MaxAbsDiff(const std::vector<double>& lhs, const std::vector<double>& rhs) {
    if (lhs.size() != rhs.size()) {
        return std::numeric_limits<double>::infinity();
    }
    double out = 0.0;
    for (std::size_t i = 0; i < lhs.size(); ++i) {
        out = std::max(out, std::abs(lhs[i] - rhs[i]));
    }
    return out;
}

bool SampleRuckigState(const ruckig::Trajectory<0>& trajectory,
                       int dof,
                       double t_s,
                       std::vector<double>* q,
                       std::vector<double>* dq,
                       std::vector<double>* ddq,
                       std::string* error) {
    if (q == nullptr || dq == nullptr || ddq == nullptr) {
        if (error) *error = "SampleRuckigState output pointer is null.";
        return false;
    }
    q->assign(static_cast<std::size_t>(dof), 0.0);
    dq->assign(static_cast<std::size_t>(dof), 0.0);
    ddq->assign(static_cast<std::size_t>(dof), 0.0);
    try {
        trajectory.at_time(t_s, *q, *dq, *ddq);
    } catch (const std::exception& ex) {
        if (error) *error = std::string("Ruckig boundary sampling failed: ") + ex.what();
        return false;
    }
    return true;
}

}  // namespace

MotionQueue::MotionQueue() = default;

bool MotionQueue::ValidateTrajectory(const TimedJointTrajectory& trajectory, std::string* error) {
    if (trajectory.points.empty()) {
        if (error) {
            *error = "TimedJointTrajectory.points is empty.";
        }
        return false;
    }

    const int dof = trajectory.points.front().q_model.size();
    if (dof <= 0) {
        if (error) {
            *error = "TimedJointTrajectory first point has invalid dof.";
        }
        return false;
    }

    double prev_time = -1.0;
    for (std::size_t i = 0; i < trajectory.points.size(); ++i) {
        const TimedJointTrajectoryPoint& pt = trajectory.points[i];
        if (!(pt.time_from_start_s >= 0.0) || !std::isfinite(pt.time_from_start_s)) {
            if (error) {
                *error = "TimedJointTrajectory contains invalid time_from_start_s.";
            }
            return false;
        }
        if (i > 0 && !(pt.time_from_start_s > prev_time)) {
            if (error) {
                *error = "TimedJointTrajectory time_from_start_s must be strictly increasing.";
            }
            return false;
        }
        if (pt.q_model.size() != dof || !pt.q_model.allFinite()) {
            if (error) {
                *error = "TimedJointTrajectory contains invalid q_model vector.";
            }
            return false;
        }
        if (pt.dq_model.size() != dof || !pt.dq_model.allFinite()) {
            if (error) {
                *error = "TimedJointTrajectory contains invalid dq_model vector.";
            }
            return false;
        }
        if (pt.ddq_model.size() != dof || !pt.ddq_model.allFinite()) {
            if (error) {
                *error = "TimedJointTrajectory contains invalid ddq_model vector.";
            }
            return false;
        }
        prev_time = pt.time_from_start_s;
    }

    if (!(trajectory.total_time_s >= trajectory.points.back().time_from_start_s) || !std::isfinite(trajectory.total_time_s)) {
        if (error) {
            *error = "TimedJointTrajectory.total_time_s is invalid or earlier than the last point.";
        }
        return false;
    }
    if (trajectory.backend == TimeParameterizationBackend::Ruckig &&
        trajectory.ruckig_segments.size() + 1 != trajectory.points.size()) {
        if (error) {
            *error = "TimedJointTrajectory Ruckig segment count does not match points.";
        }
        return false;
    }
    if (trajectory.backend == TimeParameterizationBackend::Ruckig) {
        constexpr double kBoundaryTolQ = 1e-7;
        constexpr double kBoundaryTolDq = 1e-6;
        constexpr double kBoundaryTolDdq = 1e-5;
        for (std::size_t i = 0; i < trajectory.ruckig_segments.size(); ++i) {
            const ruckig::Trajectory<0>& seg = trajectory.ruckig_segments[i];
            std::vector<double> start_q;
            std::vector<double> start_dq;
            std::vector<double> start_ddq;
            std::vector<double> end_q;
            std::vector<double> end_dq;
            std::vector<double> end_ddq;
            std::string sample_error;
            if (!SampleRuckigState(seg, dof, 0.0, &start_q, &start_dq, &start_ddq, &sample_error) ||
                !SampleRuckigState(seg, dof, seg.get_duration(), &end_q, &end_dq, &end_ddq, &sample_error)) {
                if (error) {
                    *error = sample_error;
                }
                return false;
            }

            const TimedJointTrajectoryPoint& p0 = trajectory.points[i];
            const TimedJointTrajectoryPoint& p1 = trajectory.points[i + 1];
            const double p0_q_jump = MaxAbsDiff(start_q, p0.q_model.v);
            const double p0_dq_jump = MaxAbsDiff(start_dq, p0.dq_model);
            const double p0_ddq_jump = MaxAbsDiff(start_ddq, p0.ddq_model);
            const double p1_q_jump = MaxAbsDiff(end_q, p1.q_model.v);
            const double p1_dq_jump = MaxAbsDiff(end_dq, p1.dq_model);
            const double p1_ddq_jump = MaxAbsDiff(end_ddq, p1.ddq_model);
            if (p0_q_jump > kBoundaryTolQ || p0_dq_jump > kBoundaryTolDq || p0_ddq_jump > kBoundaryTolDdq ||
                p1_q_jump > kBoundaryTolQ || p1_dq_jump > kBoundaryTolDq || p1_ddq_jump > kBoundaryTolDdq) {
                if (error) {
                    *error = "TimedJointTrajectory Ruckig boundary states do not match trajectory points.";
                }
                return false;
            }
            if (i + 1 < trajectory.ruckig_segments.size()) {
                std::vector<double> next_start_q;
                std::vector<double> next_start_dq;
                std::vector<double> next_start_ddq;
                if (!SampleRuckigState(trajectory.ruckig_segments[i + 1], dof, 0.0,
                                       &next_start_q, &next_start_dq, &next_start_ddq, &sample_error)) {
                    if (error) {
                        *error = sample_error;
                    }
                    return false;
                }
                const double q_jump = MaxAbsDiff(end_q, next_start_q);
                const double dq_jump = MaxAbsDiff(end_dq, next_start_dq);
                const double ddq_jump = MaxAbsDiff(end_ddq, next_start_ddq);
                if (q_jump > kBoundaryTolQ || dq_jump > kBoundaryTolDq || ddq_jump > kBoundaryTolDdq) {
                    if (error) {
                        *error = "TimedJointTrajectory Ruckig segments are not C2-continuous.";
                    }
                    return false;
                }
            }
        }
    }
    return true;
}

bool MotionQueue::Enqueue(const TimedJointTrajectory& trajectory,
                          const std::string& label,
                          MotionQueueEnqueueResult* out,
                          std::string* error) {
    if (out == nullptr) {
        if (error) {
            *error = "MotionQueue::Enqueue output pointer is null.";
        }
        return false;
    }
    *out = MotionQueueEnqueueResult();

    std::string validate_error;
    if (!ValidateTrajectory(trajectory, &validate_error)) {
        out->reason = validate_error;
        if (error) {
            *error = validate_error;
        }
        return false;
    }

    std::lock_guard<std::mutex> lock(mtx_);
    QueuedTrajectory item;
    item.motion_id = next_motion_id_++;
    item.label = label;
    item.trajectory = trajectory;
    queue_.push_back(item);

    out->ok = true;
    out->motion_id = item.motion_id;
    out->queue_size_after = queue_.size();
    out->reason = "ok";
    return true;
}

bool MotionQueue::Enqueue(const TimeParameterizationResult& result,
                          const std::string& label,
                          MotionQueueEnqueueResult* out,
                          std::string* error) {
    if (!result.ok) {
        if (out) {
            *out = MotionQueueEnqueueResult();
            out->reason = result.report.reason.empty() ? "TimeParameterizationResult is not successful." : result.report.reason;
        }
        if (error) {
            *error = result.report.reason.empty() ? "TimeParameterizationResult is not successful." : result.report.reason;
        }
        return false;
    }
    return Enqueue(result.trajectory, label, out, error);
}

bool MotionQueue::TryPeekFront(QueuedTrajectory* out, std::string* error) const {
    if (out == nullptr) {
        if (error) {
            *error = "MotionQueue::TryPeekFront output pointer is null.";
        }
        return false;
    }
    std::lock_guard<std::mutex> lock(mtx_);
    if (queue_.empty()) {
        if (error) {
            *error = "MotionQueue is empty.";
        }
        return false;
    }
    *out = queue_.front();
    return true;
}

bool MotionQueue::TryPopFront(QueuedTrajectory* out, std::string* error) {
    if (out == nullptr) {
        if (error) {
            *error = "MotionQueue::TryPopFront output pointer is null.";
        }
        return false;
    }
    std::lock_guard<std::mutex> lock(mtx_);
    if (queue_.empty()) {
        if (error) {
            *error = "MotionQueue is empty.";
        }
        return false;
    }
    *out = queue_.front();
    queue_.pop_front();
    return true;
}

void MotionQueue::Clear() {
    std::lock_guard<std::mutex> lock(mtx_);
    queue_.clear();
}

bool MotionQueue::Empty() const {
    std::lock_guard<std::mutex> lock(mtx_);
    return queue_.empty();
}

std::size_t MotionQueue::Size() const {
    std::lock_guard<std::mutex> lock(mtx_);
    return queue_.size();
}

MotionQueueSnapshot MotionQueue::GetSnapshot() const {
    std::lock_guard<std::mutex> lock(mtx_);
    MotionQueueSnapshot out;
    out.pending_count = queue_.size();
    out.next_motion_id = next_motion_id_;
    out.pending.reserve(queue_.size());
    for (const QueuedTrajectory& item : queue_) {
        QueuedTrajectorySummary summary;
        summary.motion_id = item.motion_id;
        summary.label = item.label;
        summary.total_time_s = item.trajectory.total_time_s;
        summary.num_points = static_cast<int>(item.trajectory.points.size());
        out.pending.push_back(summary);
    }
    return out;
}

}  // namespace robot
