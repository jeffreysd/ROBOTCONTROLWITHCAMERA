#include "robot/ethercat_streaming_bridge.hpp"

#include <cmath>

namespace robot {

EthercatStreamingBridge::EthercatStreamingBridge(EtherCATMaster& master,
                                                 RobotControlSystem& system)
    : master_(master),
      system_(system) {}

bool EthercatStreamingBridge::ValidateCommandScale(double value,
                                                   const char* name,
                                                   std::string* error) const {
    if (!std::isfinite(value) || !(value > 0.0) || !(value <= 1.0)) {
        if (error) {
            *error = std::string(name) + " must be finite and in (0, 1].";
        }
        return false;
    }
    return true;
}

bool EthercatStreamingBridge::BuildScaledPositiveLimits(const Eigen::VectorXd& src,
                                                        double scale,
                                                        const char* name,
                                                        Eigen::VectorXd* out,
                                                        std::string* error) const {
    if (out == nullptr) {
        if (error) {
            *error = std::string("output pointer is null for ") + name;
        }
        return false;
    }
    if (!ValidateCommandScale(scale, name, error)) {
        return false;
    }
    if (src.size() != system_.dof() || !src.allFinite()) {
        if (error) {
            *error = std::string(name) + " source vector is invalid.";
        }
        return false;
    }
    *out = src * scale;
    for (int i = 0; i < out->size(); ++i) {
        if (!std::isfinite((*out)[i]) || !((*out)[i] > 0.0)) {
            if (error) {
                *error = std::string(name) + " became non-positive at joint index " + std::to_string(i);
            }
            return false;
        }
    }
    return true;
}

bool EthercatStreamingBridge::Configure(const EthercatStreamingBridgeConfig& cfg,
                                        std::string* error) {
    std::string local_error;
    Eigen::VectorXd vmax_cmd;
    Eigen::VectorXd amax_cmd;
    Eigen::VectorXd jmax_cmd;
    const JointLimits limits = system_.mapper().limits();

    if (!BuildScaledPositiveLimits(limits.v_max, cfg.velocity_scale, "velocity_scale", &vmax_cmd, &local_error) ||
        !BuildScaledPositiveLimits(limits.a_max, cfg.accel_scale, "accel_scale", &amax_cmd, &local_error) ||
        !BuildScaledPositiveLimits(limits.j_max, cfg.jerk_scale, "jerk_scale", &jmax_cmd, &local_error)) {
        if (error) {
            *error = local_error;
        }
        return false;
    }
    if (cfg.target_deadband_counts < 0) {
        if (error) {
            *error = "target_deadband_counts must be >= 0.";
        }
        return false;
    }

    master_.Set_Target_Deadband_Counts(cfg.target_deadband_counts);
    master_.Enable_CSP_Ack_Gating(cfg.enable_csp_ack_gating);
    master_.Set_Joint_Command_Limits(vmax_cmd, amax_cmd, jmax_cmd);
    master_.Enable_Command_Shaper(cfg.enable_command_shaper);
    master_.Enable_RT_Streaming(cfg.enable_rt_streaming);

    cfg_ = cfg;
    configured_ = true;

    if (cfg.sync_hold_to_feedback_on_configure) {
        FeedbackSyncResult sync_result;
        if (!SyncRuntimeToFeedback(cfg.initial_sync_mode, &sync_result, &local_error)) {
            configured_ = false;
            if (error) {
                *error = local_error;
            }
            return false;
        }
    }
    return true;
}

bool EthercatStreamingBridge::configured() const { return configured_; }

bool EthercatStreamingBridge::ReadFeedback(QHw* out, std::string* error) const {
    if (out == nullptr) {
        if (error) {
            *error = "ReadFeedback output pointer is null.";
        }
        return false;
    }

    Eigen::VectorXd q(system_.dof());
    if (master_.Get_Joint_Angle_Inplace(q)) {
        *out = QHw(std::move(q));
        return true;
    }

    const Eigen::VectorXd fallback = master_.Get_Joint_Angle();
    if (fallback.size() != system_.dof() || !fallback.allFinite()) {
        if (error) {
            *error = "EtherCAT feedback read failed or returned invalid size.";
        }
        return false;
    }
    *out = QHw(fallback);
    return true;
}

bool EthercatStreamingBridge::SyncRuntimeToFeedback(FeedbackSyncMode mode,
                                                    FeedbackSyncResult* out,
                                                    std::string* error) {
    if (!configured_ && cfg_.sync_hold_to_feedback_on_configure) {
        // allowed during Configure before configured_ is latched true
    }

    QHw feedback;
    std::string local_error;
    if (!ReadFeedback(&feedback, &local_error)) {
        if (error) {
            *error = local_error;
        }
        return false;
    }

    FeedbackSyncRequest request;
    request.q_feedback_hw = feedback;
    request.mode = mode;
    return system_.SyncRuntimeToFeedback(request, out, error);
}

bool EthercatStreamingBridge::TickAndStream(double dt_s,
                                            EthercatBridgeTickResult* out,
                                            std::string* error) {
    if (out == nullptr) {
        if (error) {
            *error = "TickAndStream output pointer is null.";
        }
        return false;
    }
    *out = EthercatBridgeTickResult();

    if (!configured_) {
        const std::string msg = "EthercatStreamingBridge is not configured.";
        out->reason = msg;
        if (error) {
            *error = msg;
        }
        return false;
    }

    std::string local_error;
    if (!ReadFeedback(&out->q_feedback_hw, &local_error)) {
        out->reason = local_error;
        if (error) {
            *error = local_error;
        }
        return false;
    }

    if (!system_.TickRuntime(dt_s, &out->runtime_output, &local_error)) {
        out->reason = local_error;
        if (error) {
            *error = local_error;
        }
        return false;
    }

    const Eigen::VectorXd q_to_send = out->runtime_output.command_valid
        ? out->runtime_output.q_hw_cmd.v
        : out->q_feedback_hw.v;

    if (q_to_send.size() != system_.dof() || !q_to_send.allFinite()) {
        const std::string msg = "Computed EtherCAT command is invalid.";
        out->reason = msg;
        if (error) {
            *error = msg;
        }
        return false;
    }

    master_.Set_Target_Joint_Position(q_to_send);
    out->ok = true;
    out->reason = out->runtime_output.reason.empty() ? "ok" : out->runtime_output.reason;
    return true;
}

}  // namespace robot
