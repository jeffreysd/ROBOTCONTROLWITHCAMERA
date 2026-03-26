#pragma once
#include <array>
#include <cstdint>
#include <string>

namespace ui_min {

enum class CmdType { Start, Run, Stop, ClearFault, SetOpMode };

struct Command {
  CmdType type{CmdType::Run};
  std::string op_mode;  // e.g. "robot_debug"
  std::string cmd_fmt;  // "joint" | "base" | "tool"
  std::array<double,6> joint{};
  std::array<double,6> pose{};
  uint64_t ts_ms{0};
};

struct State {
  bool running{false};
  std::string op_mode{"robot_debug"};
  std::string cmd_fmt{"joint"};
  uint64_t ts_ms{0};

  std::array<double,6> q{};
  std::array<double,6> tcp{};
  std::array<double,6> camera_pose{};

  bool ethercat_connected{false};
  bool camera_connected{false};
  bool plc_connected{false};
};

// Start HTTP server in background thread.
// - port: listen port
// - index_html_path: file path to index.html (served at "/" and "/index.html")
bool Start(uint16_t port, const std::string& index_html_path);

// Non-blocking: try to pop one command (returns false if none or lock contention).
bool TryPopCommand(Command& out);

// Non-blocking: publish latest state snapshot for /api/state.
void PublishState(const State& s);

} // namespace ui_min
