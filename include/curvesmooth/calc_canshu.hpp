
#pragma once
namespace curvesmooth {

struct CalcCanShu {
  double J{0};
  double T1{0};
  double T2{0};
  double t1{0};
  double t2{0};
  double t3{0};
  double t4{0};
  double Js{0};
  double Je{0};
  double vs{0};
  double ve{0};
  double ae{0};
  double Ae_return{0};
  double As_return{0};
  int disCase{0};
};

} // namespace curvesmooth
