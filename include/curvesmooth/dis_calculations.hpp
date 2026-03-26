
#pragma once
#include "calc_canshu.hpp"
namespace curvesmooth {
struct DisCalculations {
  static double SJiaOne(const CalcCanShu& param, double t);
  static double SJiaTwo(const CalcCanShu& param, double t);
  static double SJiaThree(const CalcCanShu& param, double t);
  static double SYun(const CalcCanShu& param, double t);
  static double SJianOne(const CalcCanShu& param, double t);
  static double SJianTwo(const CalcCanShu& param, double t);
  static double SJianThree(const CalcCanShu& param, double t);
};
}
