#include "robot/robot_model.hpp"

#include <pinocchio/parsers/urdf.hpp>

#include <stdexcept>

namespace robot {

RobotModel::RobotModel() = default;

bool RobotModel::IsValidFrameId(const pinocchio::Model& model, pinocchio::FrameIndex fid) {
    return fid >= 0 && fid < static_cast<pinocchio::FrameIndex>(model.frames.size());
}

std::string RobotModel::MakeFrameError(const std::string& kind, const std::string& frame_name) {
    return kind + " frame not found in URDF: " + frame_name;
}

bool RobotModel::LoadUrdf(const RobotModelConfig& cfg, std::string* error) {
    if (cfg.urdf_path.empty()) {
        const std::string msg = "RobotModel::LoadUrdf requires a non-empty URDF path.";
        if (error) {
            *error = msg;
        }
        std::lock_guard<std::mutex> lk(mtx_);
        loaded_ = false;
        last_error_ = msg;
        return false;
    }
    if (cfg.tool_frame.empty()) {
        const std::string msg = "RobotModel::LoadUrdf requires a non-empty tool frame name.";
        if (error) {
            *error = msg;
        }
        std::lock_guard<std::mutex> lk(mtx_);
        loaded_ = false;
        last_error_ = msg;
        return false;
    }

    try {
        pinocchio::Model next_model;
        pinocchio::urdf::buildModel(cfg.urdf_path, next_model);

        const pinocchio::FrameIndex next_tool_fid = next_model.getFrameId(cfg.tool_frame);
        if (!IsValidFrameId(next_model, next_tool_fid)) {
            const std::string msg = MakeFrameError("tool", cfg.tool_frame);
            if (error) {
                *error = msg;
            }
            std::lock_guard<std::mutex> lk(mtx_);
            loaded_ = false;
            last_error_ = msg;
            return false;
        }

        pinocchio::FrameIndex next_tcp_fid = static_cast<pinocchio::FrameIndex>(-1);
        bool has_dedicated_tcp_frame = false;
        if (!cfg.tcp_frame.empty()) {
            const pinocchio::FrameIndex candidate = next_model.getFrameId(cfg.tcp_frame);
            if (!IsValidFrameId(next_model, candidate)) {
                const std::string msg = MakeFrameError("tcp", cfg.tcp_frame);
                if (error) {
                    *error = msg;
                }
                std::lock_guard<std::mutex> lk(mtx_);
                loaded_ = false;
                last_error_ = msg;
                return false;
            }
            next_tcp_fid = candidate;
            has_dedicated_tcp_frame = true;
        }

        std::lock_guard<std::mutex> lk(mtx_);
        model_ = next_model;
        tool_fid_ = next_tool_fid;
        tcp_fid_ = next_tcp_fid;
        tool_frame_name_ = cfg.tool_frame;
        tcp_frame_name_ = has_dedicated_tcp_frame ? cfg.tcp_frame : std::string();
        tool0_to_tcp_ = cfg.tool0_to_tcp;
        last_error_.clear();
        loaded_ = true;
        return true;
    } catch (const std::exception& ex) {
        if (error) {
            *error = ex.what();
        }
        std::lock_guard<std::mutex> lk(mtx_);
        loaded_ = false;
        last_error_ = ex.what();
        return false;
    }
}

void RobotModel::Clear() {
    std::lock_guard<std::mutex> lk(mtx_);
    loaded_ = false;
    last_error_.clear();
    model_ = pinocchio::Model();
    tool_fid_ = static_cast<pinocchio::FrameIndex>(-1);
    tcp_fid_ = static_cast<pinocchio::FrameIndex>(-1);
    tool_frame_name_ = "tool0";
    tcp_frame_name_.clear();
    tool0_to_tcp_ = pinocchio::SE3::Identity();
}

bool RobotModel::IsLoaded() const {
    std::lock_guard<std::mutex> lk(mtx_);
    return loaded_;
}

std::string RobotModel::LastError() const {
    std::lock_guard<std::mutex> lk(mtx_);
    return last_error_;
}

bool RobotModel::GetSnapshot(RobotModelSnapshot* out, std::string* error) const {
    if (out == nullptr) {
        if (error) {
            *error = "RobotModel::GetSnapshot output pointer is null.";
        }
        return false;
    }

    std::lock_guard<std::mutex> lk(mtx_);
    if (!loaded_) {
        const std::string msg = last_error_.empty() ?
            "Robot model is not loaded." :
            ("Robot model is not loaded: " + last_error_);
        if (error) {
            *error = msg;
        }
        return false;
    }

    out->model = model_;
    out->tool_fid = tool_fid_;
    out->tcp_fid = tcp_fid_;
    out->tool_frame_name = tool_frame_name_;
    out->tcp_frame_name = tcp_frame_name_;
    out->tool0_to_tcp = tool0_to_tcp_;
    out->has_dedicated_tcp_frame = IsValidFrameId(model_, tcp_fid_);
    return true;
}

RobotModelSnapshot RobotModel::GetSnapshot() const {
    RobotModelSnapshot snapshot;
    std::string error;
    if (!GetSnapshot(&snapshot, &error)) {
        throw std::runtime_error(error);
    }
    return snapshot;
}

pinocchio::Model RobotModel::model() const {
    return GetSnapshot().model;
}

pinocchio::Data RobotModel::MakeData() const {
    const pinocchio::Model m = model();
    return pinocchio::Data(m);
}

pinocchio::FrameIndex RobotModel::tool_frame_id() const {
    return GetSnapshot().tool_fid;
}

pinocchio::FrameIndex RobotModel::tcp_frame_id() const {
    return GetSnapshot().tcp_fid;
}

bool RobotModel::HasDedicatedTcpFrame() const {
    RobotModelSnapshot snapshot;
    std::string error;
    return GetSnapshot(&snapshot, &error) && snapshot.has_dedicated_tcp_frame;
}

std::string RobotModel::tool_frame_name() const {
    return GetSnapshot().tool_frame_name;
}

std::string RobotModel::tcp_frame_name() const {
    return GetSnapshot().tcp_frame_name;
}

pinocchio::SE3 RobotModel::tool0_to_tcp() const {
    return GetSnapshot().tool0_to_tcp;
}

void RobotModel::SetTool0ToTcp(const pinocchio::SE3& T_tool0_tcp) {
    std::lock_guard<std::mutex> lk(mtx_);
    tool0_to_tcp_ = T_tool0_tcp;
}

}  // namespace robot
