
#include "point_coordinates_calculation.hpp"
#include <cmath>
#include <algorithm>

namespace curvesmooth {

double PointCoordinatesCalculation::FindUByArcLength(const NURBSCurvePlanning& curve, double l, double u0, double uPredict,
                                                     double tolerance, int maxIterations)
{
  // Newton with clamped step + fallback bisection around [u0, uPredict] (ordered)
  double low = std::min(u0, uPredict);
  double high = std::max(u0, uPredict);
  low = std::max(0.0, low);
  high = std::min(1.0, high);

  double u = std::clamp(uPredict, low, high);

  for(int it=0; it<maxIterations; ++it){
    double s = curve.AdaptiveSimpson(u0, u, 1e-8, 12);
    double f = s - l;
    if (std::abs(f) < tolerance) return u;
    double df = curve.ArcLengthDifferential(u);
    if (df <= 1e-12) break;
    double step = f/df;
    u = std::clamp(u - step, low, high);
  }

  // bisection
  double a=low, b=high;
  for(int it=0; it<60; ++it){
    double mid = 0.5*(a+b);
    double s = curve.AdaptiveSimpson(u0, mid, 1e-8, 12);
    double f = s - l;
    if (std::abs(f) < tolerance) return mid;
    if (f > 0) b = mid; else a = mid;
  }
  return 0.5*(a+b);
}

std::vector<double> PointCoordinatesCalculation::NURBSpointCalculation(const std::vector<double>& siLists,
                                                                       const std::vector<double>& weights,
                                                                       const std::vector<double>& knots,
                                                                       const std::vector<Point>& controlPoints,
                                                                       int k)
{
  std::vector<double> u;
  if (siLists.empty()) return u;
  u.reserve(siLists.size());
  u.push_back(0.0);

  NURBSCurvePlanning curve(controlPoints, k);
  curve.weights = weights;
  curve.knotVector = knots;

  const double tolerance=1e-6;

  for(size_t i=1;i<siLists.size();++i){
    double l = siLists[i] - siLists[i-1];
    Point d1 = curve.Derivative1(u[i-1]);
    double a = d1.norm3();
    if (a < 1e-12) a = 1e-12;
    Point d2 = curve.Derivative2(u[i-1]);
    double uPredict = u[i-1] + (l/a) - (l*l*(d1.dot3(d2)) / (2*std::pow(a,4)));
    double utemp = FindUByArcLength(curve, l, u[i-1], uPredict, tolerance, 20);
    u.push_back(std::clamp(utemp, 0.0, 1.0));
  }
  return u;
}

} // namespace curvesmooth
