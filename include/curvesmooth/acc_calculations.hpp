
#pragma once
#include "calc_canshu.hpp"
namespace curvesmooth {
struct AccCalculations {
  static double AJiaOne(const CalcCanShu& param, double t);
  static double AJiaTwo(const CalcCanShu& param, double t);
  static double AJiaThree(const CalcCanShu& param, double t);
  static double AJianOne(const CalcCanShu& param, double t);
  static double AJianTwo(const CalcCanShu& param, double t);
  static double AJianThree(const CalcCanShu& param, double t);
};
}
