#pragma once

#include <string>

#include "ethercat.hpp"
#include "robot/robot_control_system.hpp"
#include "robot/system_types.hpp"

namespace robot {

class EthercatStreamingBridge {
public:
    EthercatStreamingBridge(EtherCATMaster& master, RobotControlSystem& system);

    bool Configure(const EthercatStreamingBridgeConfig& cfg, std::string* error = nullptr);
    bool configured() const;

    bool ReadFeedback(QHw* out, std::string* error = nullptr) const;
    bool SyncRuntimeToFeedback(FeedbackSyncMode mode,
                               FeedbackSyncResult* out,
                               std::string* error = nullptr);

    bool TickAndStream(double dt_s,
                       EthercatBridgeTickResult* out,
                       std::string* error = nullptr);

private:
    bool ValidateCommandScale(double value, const char* name, std::string* error) const;
    bool BuildScaledPositiveLimits(const Eigen::VectorXd& src,
                                   double scale,
                                   const char* name,
                                   Eigen::VectorXd* out,
                                   std::string* error) const;

    EtherCATMaster& master_;
    RobotControlSystem& system_;
    EthercatStreamingBridgeConfig cfg_;
    bool configured_{false};
};

}  // namespace robot
