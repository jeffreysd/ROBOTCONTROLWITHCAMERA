#include "robot/ethercat_defaults.hpp"

namespace robot {

std::vector<std::tuple<MotorOperationMode, int8_t, double, uint64_t, int64_t>>
MakeDefaultEthercatMotorParams() {
    return {
        {MotorOperationMode::cyclic_synchronous_position, -1, 193.6906, 131072,   106283},
        {MotorOperationMode::cyclic_synchronous_position, -1, 192.5985, 131072, -6129175},
        {MotorOperationMode::cyclic_synchronous_position,  1, 185.0494, 131072, -3469661},
        {MotorOperationMode::cyclic_synchronous_position, -1, 158.4800, 131072,   134646},
        {MotorOperationMode::cyclic_synchronous_position,  1, 136.0100, 131072, -4353078},
        {MotorOperationMode::cyclic_synchronous_position,  1, 126.0226, 131072, -5796939},
    };
}

}  // namespace robot
