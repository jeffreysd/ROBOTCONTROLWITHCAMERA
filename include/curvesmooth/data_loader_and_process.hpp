
#pragma once
#include <string>
#include <vector>
#include "point.hpp"
#include "trajectory_segment.hpp"

namespace curvesmooth {

struct DataLoaderAndProcess {
  static std::vector<Point> LoadPointsFromFile(const std::string& filePath); // CSV: x,y,z,a,c
  static std::vector<TrajectorySegment> SegmentDataPoints(const std::vector<Point>& dataPoints, double lineThreshold);
};

} // namespace curvesmooth
