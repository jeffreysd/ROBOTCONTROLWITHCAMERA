

#include"acc_calculations.hpp"
#include <cmath>
#include <algorithm>

namespace curvesmooth {

double AccCalculations::AJiaOne(const CalcCanShu& p, double t){
  double a=0, tt=0;
  double t1=p.t1, t2=p.t2, t3=p.t3;
  double T1=p.T1;
  double ae=p.ae, JJ=p.J, Js=p.Js, Je=p.Je;
  double Ae=p.Ae_return, As=p.As_return;
  int disCase=p.disCase;
  if (t < t1){
    if (disCase==14) a = As + (ae - As)*std::pow(std::sin(Js*t),2);
    else a = As + (Ae - As)*std::pow(std::sin(Js*t),2);
  }else if (t < t1+t2){
    a = Ae;
  }else if (t < t1+t2+t3){
    tt = t - t1 - T1;
    if (disCase==12) a = (Ae-ae)*std::pow(std::cos(Je*tt),2) + ae;
    else a = Ae*std::pow(std::cos(Je*tt),2);
  }else a = 0;
  return a;
}

double AccCalculations::AJiaTwo(const CalcCanShu& p, double t){
  double a=0, tt=0;
  double t1=p.t1, t2=p.t2, t3=p.t3;
  double T1=p.T1;
  double ae=p.ae, Js=p.Js, Je=p.Je;
  double Ae=p.Ae_return, As=p.As_return;
  int disCase=p.disCase;
  if (t < t1){
    if (disCase==24) a = (As-ae)*std::pow(std::cos(Je*t),2) + ae;
    else a = As;
  }else if (t < t1+t2){
    tt = t - t1;
    a = As + (Ae-As)*std::pow(std::sin(Js*tt),2);
  }else if (t < t1+t2+t3){
    tt = t - t1 - T1;
    a = Ae*std::pow(std::cos(Je*tt),2);
  }else a=0;
  return a;
}

double AccCalculations::AJiaThree(const CalcCanShu& p, double t){
  // case with As=0
  double a=0, tt=0;
  double t1=p.t1, t2=p.t2, t3=p.t3;
  double T1=p.T1;
  double Js=p.Js, Je=p.Je;
  double Ae=p.Ae_return;
  if (t < t1){
    a = Ae*std::pow(std::sin(Js*t),2);
  }else if (t < t1+t2){
    a = Ae;
  }else if (t < t1+t2+t3){
    tt = t - t1 - T1;
    a = Ae*std::pow(std::cos(Je*tt),2);
  }else a=0;
  return a;
}

double AccCalculations::AJianOne(const CalcCanShu& p, double t){
  // mirror of AJiaOne with reverse (disCase>=100)
  CalcCanShu q=p;
  q.disCase = p.disCase - 100;
  // time mapping t' = T_total - t
  double Ttot = p.t1+p.t2+p.t3+p.t4;
  double tp = std::max(0.0, Ttot - t);
  return -AJiaOne(q,tp);
}

double AccCalculations::AJianTwo(const CalcCanShu& p, double t){
  CalcCanShu q=p;
  q.disCase = p.disCase - 100;
  double Ttot = p.t1+p.t2+p.t3+p.t4;
  double tp = std::max(0.0, Ttot - t);
  return -AJiaTwo(q,tp);
}

double AccCalculations::AJianThree(const CalcCanShu& p, double t){
  CalcCanShu q=p;
  q.disCase = p.disCase - 100;
  double Ttot = p.t1+p.t2+p.t3+p.t4;
  double tp = std::max(0.0, Ttot - t);
  return -AJiaThree(q,tp);
}

} // namespace curvesmooth
