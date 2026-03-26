
#include "spe_calculations.hpp"
#include "acc_calculations.hpp"
#include <cmath>
#include <algorithm>

namespace curvesmooth {

static inline double sq(double x){ return x*x; }

double SpeCalculations::VJiaOne(const CalcCanShu& p, double t){
  const double PI=M_PI;
  double v=0, tt=0;
  double t1=p.t1, t2=p.t2, t3=p.t3;
  double T1=p.T1;
  double ae=p.ae, vs=p.vs, JJ=p.J, Js=p.Js, Je=p.Je;
  double Ae=p.Ae_return, As=p.As_return;
  int disCase=p.disCase;
  double v1 = vs + (sq(Ae)-sq(As))*PI/(4*JJ);
  double v2 = v1 + Ae*T1;
  if (t < t1){
    if (disCase==14) v = (As+ae)*t/2 - (ae-As)*std::sin(2*Js*t)/(4*Js) + vs;
    else v = (As+Ae)*t/2 - (Ae-As)*std::sin(2*Js*t)/(4*Js) + vs;
  } else if (t < t1+t2){
    tt = t - t1;
    v = v1 + Ae*tt;
  } else if (t < t1+t2+t3){
    tt = t - t1 - T1;
    if (disCase==12) v = v2 + (Ae-ae)*tt/2 + (Ae-ae)*std::sin(2*Je*tt)/(4*Je) + ae*tt;
    else v = v2 + Ae*tt/2 + Ae*std::sin(2*Je*tt)/(4*Je);
  } else {
    v = v2 + PI*sq(Ae)/(4*JJ);
  }
  return v;
}

double SpeCalculations::VJiaTwo(const CalcCanShu& p, double t){
  const double PI=M_PI;
  double v=0, tt=0;
  double t1=p.t1, t2=p.t2, t3=p.t3;
  double T1=p.T1;
  double ae=p.ae, vs=p.vs, JJ=p.J, Js=p.Js, Je=p.Je;
  double Ae=p.Ae_return, As=p.As_return;
  int disCase=p.disCase;
  double v1 = vs;
  double v2 = v1 + PI*sq(As)/(4*JJ);
  if (t < t1){
    if (disCase==24) v = (As-ae)*t/2 + (As-ae)*std::sin(2*Je*t)/(4*Je) + ae*t + vs;
    else v = vs;
  } else if (t < t1+t2){
    tt = t - t1;
    v = v2 + (As+Ae)*tt/2 - (Ae-As)*std::sin(2*Js*tt)/(4*Js);
  } else if (t < t1+t2+t3){
    tt = t - t1 - T1;
    v = (v2 + As*T1) + Ae*tt/2 + Ae*std::sin(2*Je*tt)/(4*Je);
  } else {
    v = (v2 + As*T1) + PI*sq(Ae)/(4*JJ);
  }
  return v;
}

double SpeCalculations::VJiaThree(const CalcCanShu& p, double t){
  const double PI=M_PI;
  double v=0, tt=0;
  double t1=p.t1, t2=p.t2, t3=p.t3;
  double T1=p.T1;
  double vs=p.vs, JJ=p.J, Js=p.Js, Je=p.Je;
  double Ae=p.Ae_return;
  double v1 = vs + PI*sq(Ae)/(4*JJ);
  if (t < t1){
    v = Ae*t/2 - Ae*std::sin(2*Js*t)/(4*Js) + vs;
  } else if (t < t1+t2){
    tt = t - t1;
    v = v1 + Ae*tt;
  } else if (t < t1+t2+t3){
    tt = t - t1 - T1;
    v = (v1 + Ae*T1) + Ae*tt/2 + Ae*std::sin(2*Je*tt)/(4*Je);
  } else {
    v = (v1 + Ae*T1) + PI*sq(Ae)/(4*JJ);
  }
  return v;
}

double SpeCalculations::VJianOne(const CalcCanShu& p, double t){
  CalcCanShu q=p; q.disCase = p.disCase - 100;
  double Ttot=p.t1+p.t2+p.t3+p.t4;
  double tp=std::max(0.0, Ttot - t);
  // reverse: v_dec(t)=v_end - (v_inc(tp)-v_start)
  double vinc = VJiaOne(q,tp);
  return p.ve - (vinc - q.vs);
}

double SpeCalculations::VJianTwo(const CalcCanShu& p, double t){
  CalcCanShu q=p; q.disCase = p.disCase - 100;
  double Ttot=p.t1+p.t2+p.t3+p.t4;
  double tp=std::max(0.0, Ttot - t);
  double vinc = VJiaTwo(q,tp);
  return p.ve - (vinc - q.vs);
}

double SpeCalculations::VJianThree(const CalcCanShu& p, double t){
  CalcCanShu q=p; q.disCase = p.disCase - 100;
  double Ttot=p.t1+p.t2+p.t3+p.t4;
  double tp=std::max(0.0, Ttot - t);
  double vinc = VJiaThree(q,tp);
  return p.ve - (vinc - q.vs);
}

} // namespace curvesmooth
