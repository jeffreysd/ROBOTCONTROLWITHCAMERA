
#include "mymath.hpp"
#include <cmath>
#include <stdexcept>

namespace curvesmooth {

double MyMath::FindRoot3(double a, double b, double c, double d, double leftBound, double rightBound) {
  double mid = 0.5*(leftBound + rightBound);
  double fmid = a*mid*mid*mid + b*mid*mid + c*mid + d;
  const double eps = 1e-9;
  int n=0;
  while (std::abs(fmid) >= eps && n < 1000) {
    fmid = a*mid*mid*mid + b*mid*mid + c*mid + d;
    double fleft = a*leftBound*leftBound*leftBound + b*leftBound*leftBound + c*leftBound + d;
    double y = fmid * fleft;
    if (y < 0) rightBound = mid;
    else if (y > 0) leftBound = mid;
    else { rightBound = mid; leftBound = mid; }
    mid = 0.5*(leftBound + rightBound);
    n++;
  }
  return mid;
}

double MyMath::FindRoot2(double a, double b, double c, double leftBound, double rightBound) {
  double d = b*b - 4*a*c;
  if (d < 0) return (-b)/(2*a);
  double x1 = (-b + std::sqrt(d)) / (2*a);
  double x2 = (-b - std::sqrt(d)) / (2*a);
  if (x1 >= leftBound && x1 <= rightBound) return x1;
  if (x2 >= leftBound && x2 <= rightBound) return x2;
  return x1;
}

double MyMath::CalculateNorm(const std::vector<double>& v){
  double s=0;
  for(double x: v) s += x*x;
  return std::sqrt(s);
}

std::vector<double> MyMath::NormalizeVector(const std::vector<double>& v){
  double n = CalculateNorm(v);
  if (n <= 0) return v;
  std::vector<double> out(v.size());
  for (size_t i=0;i<v.size();++i) out[i]=v[i]/n;
  return out;
}

std::vector<double> MyMath::CrossProduct(const std::vector<double>& a, const std::vector<double>& b){
  if (a.size()<3 || b.size()<3) throw std::runtime_error("CrossProduct requires 3D vectors");
  return {a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]};
}

double MyMath::Dot(const std::vector<double>& a, const std::vector<double>& b){
  double s=0;
  size_t n=std::min(a.size(), b.size());
  for(size_t i=0;i<n;++i) s += a[i]*b[i];
  return s;
}

double MyMath::CalculateAngle(const std::vector<double>& a, const std::vector<double>& b){
  double na = CalculateNorm(a);
  double nb = CalculateNorm(b);
  if (na<=0 || nb<=0) return 0;
  double cs = Dot(a,b)/(na*nb);
  if (cs>1) cs=1;
  if (cs<-1) cs=-1;
  return std::acos(cs);
}

double MyMath::RadianToDegree(double rad){ return rad * 180.0 / M_PI; }

} // namespace curvesmooth
