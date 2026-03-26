
#pragma once
#include <string>
#include <vector>
#include "point.hpp"

namespace curvesmooth {

struct TrajectorySegment {
  std::vector<Point> points;
  std::string type; // "Line" "Arc" "Curve"
  double length{0};
};

struct Curve {
  std::vector<double> knotVector;
  std::vector<Point> controlPoints;
  std::vector<double> weights;
};

} // namespace curvesmooth
