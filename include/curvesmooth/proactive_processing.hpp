
#pragma once
#include <vector>
#include "calc_canshu.hpp"

namespace curvesmooth {

struct ProactiveProcessing {
  static std::vector<CalcCanShu> SpPreProcessing(std::vector<double> L,
                                                 std::vector<double> Ve,
                                                 std::vector<double> Ae,
                                                 double J,
                                                 double Ts);
};

} // namespace curvesmooth
