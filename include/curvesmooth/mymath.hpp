
#pragma once
#include <vector>
namespace curvesmooth {
struct MyMath {
  static double FindRoot3(double a, double b, double c, double d, double leftBound, double rightBound);
  static double FindRoot2(double a, double b, double c, double leftBound, double rightBound);

  static std::vector<double> NormalizeVector(const std::vector<double>& v);
  static double CalculateNorm(const std::vector<double>& v);

  static std::vector<double> CrossProduct(const std::vector<double>& a, const std::vector<double>& b);
  static double Dot(const std::vector<double>& a, const std::vector<double>& b);
  static double CalculateAngle(const std::vector<double>& a, const std::vector<double>& b);
  static double RadianToDegree(double rad);
};
} // namespace curvesmooth
