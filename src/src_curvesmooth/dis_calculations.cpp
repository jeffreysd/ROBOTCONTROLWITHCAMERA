
#include "dis_calculations.hpp"
#include "spe_calculations.hpp"
#include <cmath>
#include <algorithm>

namespace curvesmooth {

static inline double sq(double x){ return x*x; }

double DisCalculations::SJiaOne(const CalcCanShu& p, double t){
  const double PI=M_PI;
  double s=0, tt=0;
  double t1=p.t1,t2=p.t2,t3=p.t3,T1=p.T1,T2=p.T2;
  double ae=p.ae,vs=p.vs,JJ=p.J,Js=p.Js,Je=p.Je,Ae=p.Ae_return,As=p.As_return;
  int disCase=p.disCase;
  double v1 = vs + (sq(Ae)-sq(As))*PI/(4*JJ);
  double v2 = v1 + Ae*T1;
  double s1 = (PI*vs*(Ae-As)/(2*JJ)) + sq(PI)*As*sq(Ae-As)/(8*sq(JJ)) + std::pow(Ae-As,3)*(sq(PI)/4 - 1)/(4*sq(JJ));
  double s2 = s1 + v1*T1 + sq(T1)*Ae/2;
  double s3 = s2 + PI*v2*Ae/(2*JJ) + std::pow(Ae,3)*(sq(PI)/4 + 1)/(4*sq(JJ));
  if (t <= t1){
    if (disCase==14) s = (As+ae)*sq(t)/4 - (ae-As)*sq(std::sin(Js*t))/(4*sq(Js)) + vs*t;
    else s = (As+Ae)*sq(t)/4 - (Ae-As)*sq(std::sin(Js*t))/(4*sq(Js)) + vs*t;
  } else if (t <= t1+t2){
    tt = t - t1;
    s = s1 + v1*tt + Ae*sq(tt)/2;
  } else if (t <= t1+t2+t3){
    tt = t - t1 - T1;
    if (disCase==12){
      s = s2 + v2*tt + (Ae-ae)*sq(tt)/4 + (Ae-ae)*sq(std::sin(Je*tt))/(4*sq(Je)) + ae*sq(tt)/2;
    } else {
      s = s2 + v2*tt + Ae*sq(tt)/4 + Ae*sq(std::sin(Je*tt))/(4*sq(Je));
    }
  } else {
    tt = t - t1 - T1 - t3;
    s = s3 + (v2 + PI*sq(Ae)/(4*JJ))*tt;
  }
  return s;
}

double DisCalculations::SJiaTwo(const CalcCanShu& p, double t){
  const double PI=M_PI;
  double s=0, tt=0;
  double t1=p.t1,t2=p.t2,t3=p.t3,T1=p.T1,T2=p.T2;
  double ae=p.ae,vs=p.vs,JJ=p.J,Js=p.Js,Je=p.Je,Ae=p.Ae_return,As=p.As_return;
  int disCase=p.disCase;
  double v1 = vs;
  double v2 = v1 + PI*sq(As)/(4*JJ);
  double s1 = 0;
  double s2 = PI*vs*As/(2*JJ) + std::pow(As,3)*(sq(PI)/4 + 1)/(4*sq(JJ));
  double s3 = s2 + v2*T1 + sq(T1)*As/2;
  if (t <= t1){
    if (disCase==24) s = (As-ae)*sq(t)/4 + (As-ae)*sq(std::sin(Je*t))/(4*sq(Je)) + ae*sq(t)/2 + vs*t;
    else s = vs*t;
  } else if (t <= t1+t2){
    tt = t - t1;
    s = s2 + v2*tt + (As+Ae)*sq(tt)/4 - (Ae-As)*sq(std::sin(Js*tt))/(4*sq(Js));
  } else if (t <= t1+t2+t3){
    tt = t - t1 - T1;
    double v3 = v2 + As*T1;
    s = s3 + v3*tt + Ae*sq(tt)/4 + Ae*sq(std::sin(Je*tt))/(4*sq(Je));
  } else {
    tt = t - t1 - T1 - t3;
    double v_end = v2 + As*T1 + PI*sq(Ae)/(4*JJ);
    s = (s3 + PI*(v2+As*T1)*Ae/(2*JJ) + std::pow(Ae,3)*(sq(PI)/4 + 1)/(4*sq(JJ))) + v_end*tt;
  }
  return s;
}

double DisCalculations::SJiaThree(const CalcCanShu& p, double t){
  const double PI=M_PI;
  double s=0, tt=0;
  double t1=p.t1,t2=p.t2,t3=p.t3,T1=p.T1;
  double vs=p.vs,JJ=p.J,Js=p.Js,Je=p.Je,Ae=p.Ae_return;
  double v1 = vs + PI*sq(Ae)/(4*JJ);
  double s1 = PI*vs*Ae/(2*JJ) + std::pow(Ae,3)*(sq(PI)/4 + 1)/(4*sq(JJ));
  double s2 = s1 + v1*T1 + sq(T1)*Ae/2;
  if (t <= t1){
    s = Ae*sq(t)/4 - Ae*sq(std::sin(Js*t))/(4*sq(Js)) + vs*t;
  } else if (t <= t1+t2){
    tt = t - t1;
    s = s1 + v1*tt + Ae*sq(tt)/2;
  } else if (t <= t1+t2+t3){
    tt = t - t1 - T1;
    double v2 = v1 + Ae*T1;
    s = s2 + v2*tt + Ae*sq(tt)/4 + Ae*sq(std::sin(Je*tt))/(4*sq(Je));
  } else {
    tt = t - t1 - T1 - t3;
    double v_end = v1 + Ae*T1 + PI*sq(Ae)/(4*JJ);
    s = (s2 + PI*(v1+Ae*T1)*Ae/(2*JJ) + std::pow(Ae,3)*(sq(PI)/4 + 1)/(4*sq(JJ))) + v_end*tt;
  }
  return s;
}

double DisCalculations::SYun(const CalcCanShu& p, double t){
  // constant speed: s = vs*t
  return p.vs * t;
}

double DisCalculations::SJianOne(const CalcCanShu& p, double t){
  CalcCanShu q=p; q.disCase = p.disCase - 100;
  double Ttot = p.t1+p.t2+p.t3+p.t4;
  double tp = std::max(0.0, Ttot - t);
  double s_inc = SJiaOne(q,tp);
  double s_tot = SJiaOne(q,Ttot);
  return s_tot - s_inc;
}

double DisCalculations::SJianTwo(const CalcCanShu& p, double t){
  CalcCanShu q=p; q.disCase = p.disCase - 100;
  double Ttot = p.t1+p.t2+p.t3+p.t4;
  double tp = std::max(0.0, Ttot - t);
  double s_inc = SJiaTwo(q,tp);
  double s_tot = SJiaTwo(q,Ttot);
  return s_tot - s_inc;
}

double DisCalculations::SJianThree(const CalcCanShu& p, double t){
  CalcCanShu q=p; q.disCase = p.disCase - 100;
  double Ttot = p.t1+p.t2+p.t3+p.t4;
  double tp = std::max(0.0, Ttot - t);
  double s_inc = SJiaThree(q,tp);
  double s_tot = SJiaThree(q,Ttot);
  return s_tot - s_inc;
}

} // namespace curvesmooth
