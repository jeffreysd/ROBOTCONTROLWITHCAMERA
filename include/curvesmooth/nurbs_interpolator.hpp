
#pragma once
#include <vector>
#include "matrix.hpp"

namespace curvesmooth {

struct NURBSInterpolator {
  // input: ControlPoints Nx3, Knots M, Weights N, order k (degree)
  static Matrix InterpolateAdaptive(const Matrix& ControlPoints,
                                             const std::vector<double>& Knots,
                                             const std::vector<double>& Weights,
                                             int k,
                                             double Ts,
                                             double delta,
                                             double An,
                                             double Jn,
                                             double Vmax);

  static std::vector<std::vector<double>> GenerateSmoothVelocity(const std::vector<double>& Length,
                                                                 const std::vector<double>& VelocityConstraint,
                                                                 const std::vector<double>& AccelerationConstraint,
                                                                 double Ts,
                                                                 double Jn);
};

} // namespace curvesmooth
