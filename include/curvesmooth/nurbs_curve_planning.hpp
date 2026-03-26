
#pragma once
#include <vector>
#include "point.hpp"

namespace curvesmooth {

class NURBSCurvePlanning {
public:
  std::vector<Point> controlPoints;
  std::vector<double> weights;
  std::vector<double> knotVector;
  int degree{3};

  explicit NURBSCurvePlanning(const std::vector<Point>& pts, int k);

  double N(int i, int k, double u) const;
  Point CalculatePoint(double u) const;

  double BasisFunctionDerivative(int i, int degree, double u) const;
  double BasisFunctionSecondDerivative(int i, int degree, double u) const;

  Point Derivative1(double u) const;
  Point Derivative2(double u) const;

  double Curvature(double u) const;

  // speed bound from curvature and chord error
  double CalculateVi(double delta, double Ts, double An, double Vmax, double u) const;

  double ArcLengthDifferential(double u) const;

  double CalculateSegmentLengthSimpson(double a, double b, int n=100) const;
  double Simpson(double a, double b) const;
  double AdaptiveSimpson(double a, double b, double eps=1e-8, int maxRecursion=20) const;

  double CalculateArcLength(double a, double b); // calls AdaptiveSimpson and records u values
  std::vector<double> GetUValues(double a, double b) const;

  void GetArcLengthsAndSpeeds(double Ts, double delta, double An, double Vmax,
                              const std::vector<double>& uValues,
                              std::vector<double>& arcLengths,
                              std::vector<double>& speeds) const;

  void CalculateAcceleration(double An, double lastSpeed, double lastLength,
                             const std::vector<double>& arcLengths,
                             const std::vector<double>& speeds,
                             std::vector<double>& planSpeed,
                             std::vector<double>& planAcceleration,
                             std::vector<double>& planLengths) const;
private:
  mutable std::vector<double> recordedU_;
  void RecordUValuesRecursive(double a, double b, double eps, int depth) const;
};

} // namespace curvesmooth
