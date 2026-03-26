
#include "data_loader_and_process.hpp"
#include <fstream>
#include <sstream>
#include <stdexcept>

namespace curvesmooth {

std::vector<Point> DataLoaderAndProcess::LoadPointsFromFile(const std::string& filePath){
  std::vector<Point> dataPoints;
  std::ifstream ifs(filePath);
  if (!ifs) throw std::runtime_error("Cannot open file: " + filePath);
  std::string line;
  while (std::getline(ifs,line)){
    if (line.empty()) continue;
    std::stringstream ss(line);
    std::string tok;
    std::vector<double> vals;
    while (std::getline(ss,tok,',')){
      if (!tok.empty()) vals.push_back(std::stod(tok));
    }
    if (vals.size() >= 5){
      dataPoints.emplace_back(vals[0],vals[1],vals[2],vals[3],vals[4]);
    } else if (vals.size()>=3){
      dataPoints.emplace_back(vals[0],vals[1],vals[2]);
    }
  }
  return dataPoints;
}

std::vector<TrajectorySegment> DataLoaderAndProcess::SegmentDataPoints(const std::vector<Point>& dataPoints, double lineThreshold){
  std::vector<TrajectorySegment> segments;
  if (dataPoints.empty()) return segments;
  std::vector<Point> current;
  current.push_back(dataPoints.front());

  for(size_t i=1;i<dataPoints.size();++i){
    double dist = dataPoints[i].distanceTo(dataPoints[i-1]);
    if (dist > lineThreshold){
      if (current.size() > 1){
        TrajectorySegment seg;
        seg.points = current;
        seg.type = (current.size() < 5) ? "Arc" : "Curve";
        seg.length = 0.0;
        for(size_t k=1;k<current.size();++k) seg.length += current[k].distanceTo(current[k-1]);
        segments.push_back(std::move(seg));
      }
      current.clear();
    }
    current.push_back(dataPoints[i]);
  }
  if (current.size()>1){
    TrajectorySegment seg;
    seg.points = current;
    seg.type = (current.size() < 5) ? "Arc" : "Curve";
    seg.length = 0.0;
    for(size_t k=1;k<current.size();++k) seg.length += current[k].distanceTo(current[k-1]);
    segments.push_back(std::move(seg));
  }
  return segments;
}

} // namespace curvesmooth
