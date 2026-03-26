#pragma once

#include <tuple>
#include <vector>

#include "ethercat.hpp"

namespace robot {

std::vector<std::tuple<MotorOperationMode, int8_t, double, uint64_t, int64_t>>
MakeDefaultEthercatMotorParams();

}  // namespace robot
