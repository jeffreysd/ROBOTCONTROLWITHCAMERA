
#pragma once
#include <vector>
#include "point.hpp"
#include "nurbs_curve_planning.hpp"

namespace curvesmooth {

struct PointCoordinatesCalculation {
  static std::vector<double> NURBSpointCalculation(const std::vector<double>& siLists,
                                                   const std::vector<double>& weights,
                                                   const std::vector<double>& knots,
                                                   const std::vector<Point>& controlPoints,
                                                   int k);
  static double FindUByArcLength(const NURBSCurvePlanning& curve, double l, double u0, double uPredict,
                                double tolerance, int maxIterations);
};

} // namespace curvesmooth
