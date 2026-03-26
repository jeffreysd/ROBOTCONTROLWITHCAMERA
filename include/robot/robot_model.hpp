#pragma once

#include <pinocchio/fwd.hpp>
#include <pinocchio/multibody/data.hpp>
#include <pinocchio/multibody/model.hpp>
#include <pinocchio/spatial/se3.hpp>

#include <mutex>
#include <string>

#include "robot/robot_types.hpp"

namespace robot {

struct RobotModelSnapshot {
    pinocchio::Model model;
    pinocchio::FrameIndex tool_fid{static_cast<pinocchio::FrameIndex>(-1)};
    pinocchio::FrameIndex tcp_fid{static_cast<pinocchio::FrameIndex>(-1)};
    std::string tool_frame_name;
    std::string tcp_frame_name;
    pinocchio::SE3 tool0_to_tcp{pinocchio::SE3::Identity()};

    bool has_dedicated_tcp_frame{false};
};

class RobotModel {
public:
    RobotModel();

    bool LoadUrdf(const RobotModelConfig& cfg, std::string* error = nullptr);
    void Clear();

    bool IsLoaded() const;
    std::string LastError() const;

    bool GetSnapshot(RobotModelSnapshot* out, std::string* error = nullptr) const;
    RobotModelSnapshot GetSnapshot() const;

    pinocchio::Model model() const;
    pinocchio::Data MakeData() const;

    pinocchio::FrameIndex tool_frame_id() const;
    pinocchio::FrameIndex tcp_frame_id() const;
    bool HasDedicatedTcpFrame() const;

    std::string tool_frame_name() const;
    std::string tcp_frame_name() const;

    pinocchio::SE3 tool0_to_tcp() const;
    void SetTool0ToTcp(const pinocchio::SE3& T_tool0_tcp);

private:
    static bool IsValidFrameId(const pinocchio::Model& model, pinocchio::FrameIndex fid);
    static std::string MakeFrameError(const std::string& kind, const std::string& frame_name);

    mutable std::mutex mtx_;
    bool loaded_{false};
    std::string last_error_;

    pinocchio::Model model_;
    pinocchio::FrameIndex tool_fid_{static_cast<pinocchio::FrameIndex>(-1)};
    pinocchio::FrameIndex tcp_fid_{static_cast<pinocchio::FrameIndex>(-1)};
    std::string tool_frame_name_{"tool0"};
    std::string tcp_frame_name_;
    pinocchio::SE3 tool0_to_tcp_{pinocchio::SE3::Identity()};
};

}  // namespace robot
