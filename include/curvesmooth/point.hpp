
#pragma once
#include <cmath>
#include <ostream>

namespace curvesmooth {

struct Point {
  double x{0}, y{0}, z{0}, a{0}, c{0};

  Point() = default;
  Point(double x_, double y_, double z_, double a_=0.0, double c_=0.0) : x(x_), y(y_), z(z_), a(a_), c(c_) {}

  Point operator+(const Point& other) const { return Point{x+other.x, y+other.y, z+other.z, a+other.a, c+other.c}; }
  Point operator-(const Point& other) const { return Point{x-other.x, y-other.y, z-other.z, a-other.a, c-other.c}; }
  Point operator*(double s) const { return Point{x*s, y*s, z*s, a*s, c*s}; }

  double dot3(const Point& other) const { return x*other.x + y*other.y + z*other.z; }

  double norm3() const { return std::sqrt(x*x + y*y + z*z); }

  static Point cross3(const Point& a, const Point& b) {
    return Point{a.y*b.z - a.z*b.y, a.z*b.x - a.x*b.z, a.x*b.y - a.y*b.x};
  }

  double distanceTo(const Point& other) const {
    const double dx = x-other.x, dy=y-other.y, dz=z-other.z;
    return std::sqrt(dx*dx + dy*dy + dz*dz);
  }
};

inline std::ostream& operator<<(std::ostream& os, const Point& p){
  os << "Point(" << p.x << "," << p.y << "," << p.z << "," << p.a << "," << p.c << ")";
  return os;
}

} // namespace curvesmooth
