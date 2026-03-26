#pragma once

#include <string>
#include <vector>

#include "robot/system_types.hpp"

namespace robot {

RobotControlSystemConfig MakeDefaultRobotControlSystemConfig(const std::string& urdf_path);
QHw MakeDefaultBentHomeQHw();
std::vector<QHw> MakeIndustrialPrepPoseLibraryQHw();
std::string DefaultProjectUrdfPath();
std::string DefaultIndustrialPrepPoseLibraryPath();
bool LoadIndustrialPrepPoseLibraryQHw(const std::string& path,
                                      std::vector<QHw>* out,
                                      std::string* error = nullptr);

}  // namespace robot
