
#include "nurbs_curve_planning.hpp"
#include <cmath>
#include <algorithm>

namespace curvesmooth {

NURBSCurvePlanning::NURBSCurvePlanning(const std::vector<Point>& pts, int k)
: controlPoints(pts), degree(k) {}

double NURBSCurvePlanning::N(int i, int k, double u) const {
  double a=0.0, b=0.0;
  if (k==0){
    if (u >= knotVector[i] && u <= knotVector[i+1]) return 1.0;
    return 0.0;
  }
  if (knotVector[i+k] - knotVector[i] != 0.0) a = (u - knotVector[i])/(knotVector[i+k]-knotVector[i]);
  if (knotVector[i+k+1] - knotVector[i+1] != 0.0) b = (knotVector[i+k+1] - u)/(knotVector[i+k+1]-knotVector[i+1]);
  return a*N(i,k-1,u) + b*N(i+1,k-1,u);
}

Point NURBSCurvePlanning::CalculatePoint(double u) const {
  int n = static_cast<int>(controlPoints.size()) - 1;
  Point result;
  double denom=0.0;
  for(int i=0;i<=n;i++){
    double factor = N(i, degree, u) * weights[i];
    denom += factor;
    result.x += factor*controlPoints[i].x;
    result.y += factor*controlPoints[i].y;
    result.z += factor*controlPoints[i].z;
  }
  if (denom != 0){
    result.x /= denom; result.y /= denom; result.z /= denom;
  }
  return result;
}

double NURBSCurvePlanning::BasisFunctionDerivative(int i, int degree_, double u) const {
  if (degree_==0) return 0.0;
  double left=0, right=0;
  if ((knotVector[i+degree_] - knotVector[i]) != 0.0)
    left = degree_ / (knotVector[i+degree_] - knotVector[i]) * N(i, degree_-1, u);
  if ((knotVector[i+degree_+1] - knotVector[i+1]) != 0.0)
    right = degree_ / (knotVector[i+degree_+1] - knotVector[i+1]) * N(i+1, degree_-1, u);
  return left - right;
}

double NURBSCurvePlanning::BasisFunctionSecondDerivative(int i, int degree_, double u) const {
  if (degree_<=1) return 0.0;
  double term1=0, term2=0, term3=0, term4=0;
  if ((knotVector[i+degree_] - knotVector[i]) != 0.0)
    term1 = degree_ / (knotVector[i+degree_] - knotVector[i]) * BasisFunctionDerivative(i, degree_-1, u);
  if ((knotVector[i+degree_+1] - knotVector[i+1]) != 0.0)
    term2 = degree_ / (knotVector[i+degree_+1] - knotVector[i+1]) * BasisFunctionDerivative(i+1, degree_-1, u);
  return term1 - term2; // matches the C# form used in file (second deriv computed via derivative recursion)
}

Point NURBSCurvePlanning::Derivative1(double u) const {
  int n = static_cast<int>(controlPoints.size()) - 1;
  Point numerator; double denom=0;
  Point numerator_d; double denom_d=0;
  for(int i=0;i<=n;i++){
    double Ni = N(i, degree, u);
    double wi = weights[i];
    denom += Ni*wi;
    numerator.x += Ni*wi*controlPoints[i].x;
    numerator.y += Ni*wi*controlPoints[i].y;
    numerator.z += Ni*wi*controlPoints[i].z;

    double dNi = BasisFunctionDerivative(i, degree, u);
    denom_d += dNi*wi;
    numerator_d.x += dNi*wi*controlPoints[i].x;
    numerator_d.y += dNi*wi*controlPoints[i].y;
    numerator_d.z += dNi*wi*controlPoints[i].z;
  }
  if (denom==0) return Point{};
  // quotient rule: (num/den)' = (num_d*den - num*den_d)/den^2
  Point out;
  out.x = (numerator_d.x*denom - numerator.x*denom_d)/(denom*denom);
  out.y = (numerator_d.y*denom - numerator.y*denom_d)/(denom*denom);
  out.z = (numerator_d.z*denom - numerator.z*denom_d)/(denom*denom);
  return out;
}

Point NURBSCurvePlanning::Derivative2(double u) const {
  int n = static_cast<int>(controlPoints.size()) - 1;
  Point num; double den=0;
  Point num1; double den1=0;
  Point num2; double den2=0;

  for(int i=0;i<=n;i++){
    double Ni = N(i, degree, u);
    double wi = weights[i];
    den += Ni*wi;
    num.x += Ni*wi*controlPoints[i].x;
    num.y += Ni*wi*controlPoints[i].y;
    num.z += Ni*wi*controlPoints[i].z;

    double dNi = BasisFunctionDerivative(i, degree, u);
    den1 += dNi*wi;
    num1.x += dNi*wi*controlPoints[i].x;
    num1.y += dNi*wi*controlPoints[i].y;
    num1.z += dNi*wi*controlPoints[i].z;

    double ddNi = BasisFunctionSecondDerivative(i, degree, u);
    den2 += ddNi*wi;
    num2.x += ddNi*wi*controlPoints[i].x;
    num2.y += ddNi*wi*controlPoints[i].y;
    num2.z += ddNi*wi*controlPoints[i].z;
  }
  if (den==0) return Point{};

  // Second derivative of quotient: derived from C# (kept compact)
  // r = num/den
  // r' = (num1*den - num*den1)/den^2
  // r'' = (num2*den - num*den2)/den^2 - 2*(den1/den)*r'
  Point r1;
  r1.x = (num1.x*den - num.x*den1)/(den*den);
  r1.y = (num1.y*den - num.y*den1)/(den*den);
  r1.z = (num1.z*den - num.z*den1)/(den*den);

  Point r2;
  r2.x = (num2.x*den - num.x*den2)/(den*den) - 2.0*(den1/den)*r1.x;
  r2.y = (num2.y*den - num.y*den2)/(den*den) - 2.0*(den1/den)*r1.y;
  r2.z = (num2.z*den - num.z*den2)/(den*den) - 2.0*(den1/den)*r1.z;
  return r2;
}

double NURBSCurvePlanning::Curvature(double u) const {
  Point d1 = Derivative1(u);
  Point d2 = Derivative2(u);
  Point cross = Point::cross3(d1,d2);
  double num = cross.norm3();
  double den = std::pow(d1.norm3(), 3);
  if (den <= 1e-12) return 0.0;
  return num/den;
}

double NURBSCurvePlanning::CalculateVi(double delta, double Ts, double An, double Vmax, double u) const {
  double kappa = Curvature(u);
  if (kappa <= 1e-12) return Vmax;
  // chord error bound for circular approx: delta ~= kappa*v^2*Ts^2/8  => v <= sqrt(8*delta/(kappa*Ts^2))
  double v_delta = std::sqrt(std::max(0.0, 8.0*delta/(kappa*Ts*Ts)));
  double v_an = std::sqrt(std::max(0.0, An/std::max(kappa,1e-12)));
  return std::min({Vmax, v_delta, v_an});
}

double NURBSCurvePlanning::ArcLengthDifferential(double u) const {
  return Derivative1(u).norm3();
}

double NURBSCurvePlanning::Simpson(double a, double b) const {
  double c = 0.5*(a+b);
  return (b-a)/6.0 * (ArcLengthDifferential(a) + 4.0*ArcLengthDifferential(c) + ArcLengthDifferential(b));
}

double NURBSCurvePlanning::AdaptiveSimpson(double a, double b, double eps, int maxRecursion) const{
  double c = 0.5*(a+b);
  double S = Simpson(a,b);
  double Sleft = Simpson(a,c);
  double Sright = Simpson(c,b);
  if (maxRecursion<=0 || std::abs(Sleft+Sright - S) < 15*eps){
    return Sleft + Sright + (Sleft+Sright - S)/15.0;
  }
  return AdaptiveSimpson(a,c,eps/2.0,maxRecursion-1) + AdaptiveSimpson(c,b,eps/2.0,maxRecursion-1);
}

void NURBSCurvePlanning::RecordUValuesRecursive(double a, double b, double eps, int depth) const {
  recordedU_.push_back(a);
  if (depth<=0) { recordedU_.push_back(b); return; }
  double c=0.5*(a+b);
  double S = Simpson(a,b);
  double Sleft=Simpson(a,c);
  double Sright=Simpson(c,b);
  if (std::abs(Sleft+Sright - S) < 15*eps){
    recordedU_.push_back(b);
    return;
  }
  RecordUValuesRecursive(a,c,eps/2.0,depth-1);
  RecordUValuesRecursive(c,b,eps/2.0,depth-1);
}

double NURBSCurvePlanning::CalculateArcLength(double a, double b){
  recordedU_.clear();
  RecordUValuesRecursive(a,b,1e-8,20);
  std::sort(recordedU_.begin(), recordedU_.end());
  recordedU_.erase(std::unique(recordedU_.begin(), recordedU_.end()), recordedU_.end());
  return AdaptiveSimpson(a,b,1e-8,20);
}

std::vector<double> NURBSCurvePlanning::GetUValues(double, double) const {
  return recordedU_;
}

void NURBSCurvePlanning::GetArcLengthsAndSpeeds(double Ts, double delta, double An, double Vmax,
                                                const std::vector<double>& uValues,
                                                std::vector<double>& arcLengths,
                                                std::vector<double>& speeds) const
{
  arcLengths.clear(); speeds.clear();
  arcLengths.reserve(uValues.size());
  speeds.reserve(uValues.size());

  double s=0.0;
  arcLengths.push_back(0.0);
  speeds.push_back(CalculateVi(delta,Ts,An,Vmax,uValues.front()));

  for(size_t i=1;i<uValues.size();++i){
    double u0=uValues[i-1], u1=uValues[i];
    double ds = AdaptiveSimpson(u0,u1,1e-8,15);
    s += ds;
    arcLengths.push_back(s);
    speeds.push_back(CalculateVi(delta,Ts,An,Vmax,u1));
  }
}

void NURBSCurvePlanning::CalculateAcceleration(double An, double lastSpeed, double lastLength,
                                               const std::vector<double>& arcLengths,
                                               const std::vector<double>& speeds,
                                               std::vector<double>& planSpeed,
                                               std::vector<double>& planAcceleration,
                                               std::vector<double>& planLengths) const
{
  // A simple forward-backward pass enforcing a_t <= An and endpoint continuity.
  const size_t n = arcLengths.size();
  planSpeed.assign(n,0.0);
  planAcceleration.assign(n,0.0);
  planLengths.assign(n,0.0);
  if (n==0) return;

  planLengths = arcLengths;
  planSpeed[0] = (lastSpeed>=0)? lastSpeed : std::min(speeds[0], speeds[0]);
  planAcceleration[0] = 0.0;

  // forward
  for(size_t i=1;i<n;i++){
    double ds = arcLengths[i] - arcLengths[i-1];
    double vmax = speeds[i];
    double vprev = planSpeed[i-1];
    double v_possible = std::sqrt(std::max(0.0, vprev*vprev + 2.0*An*ds));
    planSpeed[i] = std::min(vmax, v_possible);
  }
  // backward (to allow decel)
  for(size_t i=n-1;i>0;i--){
    double ds = arcLengths[i] - arcLengths[i-1];
    double vnext = planSpeed[i];
    double v_possible = std::sqrt(std::max(0.0, vnext*vnext + 2.0*An*ds));
    if (planSpeed[i-1] > v_possible) planSpeed[i-1]=v_possible;
  }
  // acceleration estimate
  for(size_t i=1;i<n;i++){
    double ds = arcLengths[i] - arcLengths[i-1];
    double v0 = planSpeed[i-1];
    double v1 = planSpeed[i];
    if (ds>1e-12) planAcceleration[i] = (v1*v1 - v0*v0)/(2.0*ds);
  }
}

} // namespace curvesmooth
