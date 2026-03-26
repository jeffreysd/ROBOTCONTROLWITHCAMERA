
#pragma once
#include <vector>
#include "matrix.hpp"

namespace curvesmooth {

struct GlobalInterpolationFitting {
  static void CalculateKnotVector(const Matrix& points, std::vector<double>& U, std::vector<double>& u, std::vector<double>& Knots, int degree);
  static Matrix SolveControlPoints(const Matrix& points, const std::vector<double>& Knots, int p);

  // helpers (ported; kept public for debugging)
  static Matrix MultiplyAndSlice(const Matrix& A, const Matrix& B, int startRow, int endRow);
  static Matrix SolveLinearSystem(const Matrix& A, const Matrix& B);
  static Matrix SolveFitFiveAxisControlPoints(const Matrix& points, const std::vector<double>& Knots, int p);
};

} // namespace curvesmooth
