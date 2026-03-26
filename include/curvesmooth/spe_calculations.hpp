
#pragma once
#include "calc_canshu.hpp"
namespace curvesmooth {
struct SpeCalculations {
  static double VJiaOne(const CalcCanShu& param, double t);
  static double VJiaTwo(const CalcCanShu& param, double t);
  static double VJiaThree(const CalcCanShu& param, double t);
  static double VJianOne(const CalcCanShu& param, double t);
  static double VJianTwo(const CalcCanShu& param, double t);
  static double VJianThree(const CalcCanShu& param, double t);
};
}
