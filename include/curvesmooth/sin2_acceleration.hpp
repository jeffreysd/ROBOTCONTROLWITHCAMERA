
#pragma once
#include "calc_canshu.hpp"
namespace curvesmooth {

struct Sin2Acceleration {
  static CalcCanShu CaseOne(double Ve, double Ae, double Vs, double As, double J, double L);
  static CalcCanShu CaseTwo(double Ve, double Ae, double Vs, double As, double J, double L);
  static CalcCanShu CaseThree(double Ve, double Ae, double ae, double Vs, double As, double J, double L);
  static CalcCanShu CaseFour(double Ve, double Ae, double Vs, double As, double J, double L);
};

} // namespace curvesmooth
