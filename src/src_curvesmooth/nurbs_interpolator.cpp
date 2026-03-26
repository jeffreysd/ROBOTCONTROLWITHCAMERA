
#include "nurbs_interpolator.hpp"
#include "nurbs_curve_planning.hpp"
#include "point_coordinates_calculation.hpp"
#include "proactive_processing.hpp"
#include "param_sender.hpp"
#include <algorithm>

namespace curvesmooth {

static std::vector<Point> ConvertArrayToPointList(const Matrix& arr){
  std::vector<Point> pts; pts.reserve(arr.rows());
  for(int i=0;i<arr.rows();++i) pts.emplace_back(arr(i,0), arr(i,1), arr(i,2));
  return pts;
}

Matrix NURBSInterpolator::InterpolateAdaptive(const Matrix& ControlPoints,
                                                       const std::vector<double>& Knots,
                                                       const std::vector<double>& Weights,
                                                       int k,
                                                       double Ts,
                                                       double delta,
                                                       double An,
                                                       double Jn,
                                                       double Vmax)
{
  std::vector<Point> controlPoints = ConvertArrayToPointList(ControlPoints);
  NURBSCurvePlanning curve(controlPoints, k);
  curve.weights = Weights;
  curve.knotVector = Knots;

  double a=0.0, b=1.0;
  double lastSpeed=-1;
  double lastLength=0;

  curve.CalculateArcLength(a,b);
  std::vector<double> uValues = curve.GetUValues(a,b);

  std::vector<double> arcLengths, speeds;
  curve.GetArcLengthsAndSpeeds(Ts, delta, An, Vmax, uValues, arcLengths, speeds);

  std::vector<double> planSpeed, planAcc, planLen;
  curve.CalculateAcceleration(An, lastSpeed, lastLength, arcLengths, speeds, planSpeed, planAcc, planLen);

  // Build segment arrays
  const int N = static_cast<int>(planLen.size()) - 1;
  std::vector<double> Length(N), Ve(N), Ae(N);
  for(int i=0;i<N;i++){
    Length[i] = planLen[i+1] - planLen[i];
    Ve[i] = planSpeed[i+1];
    Ae[i] = std::abs(planAcc[i+1]); // treat as limit
    if (Ae[i] < 1e-6) Ae[i]=1e-6;
  }

  std::vector<std::vector<double>> siLists = GenerateSmoothVelocity(Length, Ve, Ae, Ts, Jn);
  std::vector<double> siArray;
  for(const auto& seg : siLists) siArray.insert(siArray.end(), seg.begin(), seg.end());

  std::vector<double> u = PointCoordinatesCalculation::NURBSpointCalculation(siArray, Weights, Knots, controlPoints, k);

  Matrix out(u.size(), 3);
  for(size_t i=0;i<u.size();++i){
    Point p = curve.CalculatePoint(u[i]);
    out((int)i,0)=p.x; out((int)i,1)=p.y; out((int)i,2)=p.z;
  }
  return out;
}

std::vector<std::vector<double>> NURBSInterpolator::GenerateSmoothVelocity(const std::vector<double>& Length,
                                                                          const std::vector<double>& VelocityConstraint,
                                                                          const std::vector<double>& AccelerationConstraint,
                                                                          double Ts,
                                                                          double Jn)
{
  auto param = ProactiveProcessing::SpPreProcessing(Length, VelocityConstraint, AccelerationConstraint, Jn, Ts);

  std::vector<double> listOfTime, listOfSi, listOfViCF, listOfAccCF, listOfViQD, listOfAccQD;
  return ParamSender::DisInterpolation2(Ts, Length, param, listOfTime, listOfSi, listOfViCF, listOfAccCF, listOfViQD, listOfAccQD);
}

} // namespace curvesmooth
