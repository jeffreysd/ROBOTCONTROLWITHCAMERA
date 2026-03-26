
#include "sin2_acceleration.hpp"
#include "mymath.hpp"
#include <cmath>
#include <algorithm>

namespace curvesmooth {

static inline double sq(double x){ return x*x; }

CalcCanShu Sin2Acceleration::CaseOne(double Ve, double Ae, double Vs, double As, double J, double L){
  CalcCanShu out;
  const double PI = M_PI;
  double T1 = (Ve - Vs) / Ae - PI * (2 * Ae - sq(As) / Ae) / (4 * J);
  if (T1 < 0){
    T1 = 0;
    Ae = std::sqrt(2 * J * (Ve - Vs) / PI + sq(As) / 2);
  }
  if (As >= Ae && As != 0){
    return CaseTwo(Ve,Ae,Vs,As,J,L);
  }

  double V1 = Vs + (sq(Ae) - sq(As)) * PI / (4 * J);
  double V2 = V1 + Ae * T1;
  double V3 = V2 + PI * sq(Ae) / (4 * J);

  double S1 = (Vs * PI * (Ae - As) / (2 * J)) + sq(PI) * As * sq(Ae - As) / (8 * sq(J)) + std::pow(Ae - As, 3) * (sq(PI) / 4 - 1) / (4 * sq(J));
  double S2 = S1 + V1 * T1 + sq(T1) * Ae / 2;
  double S3 = S2 + PI * V2 * Ae / (2 * J) + std::pow(Ae, 3) * (sq(PI) / 4 + 1) / (4 * sq(J));

  double T2 = (L - S3) / V3;
  if (T2 < 0) {
    // fall back to CaseFour (short move)
    return CaseFour(Ve,Ae,Vs,As,J,L);
  }

  double t1 = PI * (Ae - As) / (2 * J);
  double t2 = T1;
  double t3 = PI * Ae / (2 * J);
  double t4 = T2;

  out.J = J;
  out.T1 = T1; out.T2 = T2;
  out.t1 = t1; out.t2 = t2; out.t3 = t3; out.t4 = t4;
  out.Js = J / (Ae - As);
  out.Je = J / Ae;
  out.vs = Vs; out.ve = Ve;
  out.ae = 0;
  out.Ae_return = Ae;
  out.As_return = As;
  out.disCase = 1;
  return out;
}

CalcCanShu Sin2Acceleration::CaseTwo(double Ve, double Ae, double Vs, double As, double J, double L){
  CalcCanShu out;
  const double PI = M_PI;
  double T1 = (Ve - Vs) / As - PI * (2 * As - sq(Ae) / As) / (4 * J);
  if (T1 < 0){
    T1 = 0;
    As = std::sqrt(2 * J * (Ve - Vs) / PI + sq(Ae) / 2);
  }

  double V1 = Vs;
  double V2 = V1 + PI * sq(As) / (4 * J);
  double V3 = V2 + As * T1;

  double S1 = 0;
  double S2 = PI * Vs * As / (2 * J) + std::pow(As, 3) * (sq(PI)/4 + 1) / (4 * sq(J));
  double S3 = S2 + V2 * T1 + sq(T1) * As / 2;

  double T2 = (L - S3) / V3;
  if (T2 < 0) return CaseFour(Ve,Ae,Vs,As,J,L);

  double t1 = PI * As / (2 * J);
  double t2 = T1;
  double t3 = 0;
  double t4 = T2;

  out.J = J;
  out.T1=T1; out.T2=T2;
  out.t1=t1; out.t2=t2; out.t3=t3; out.t4=t4;
  out.Js = J/As;
  out.Je = 0;
  out.vs=Vs; out.ve=Ve;
  out.ae=0;
  out.Ae_return=As; // follow C#: Ae_return stores max accel used
  out.As_return=0;
  out.disCase=2;
  return out;
}

CalcCanShu Sin2Acceleration::CaseThree(double Ve, double Ae, double ae, double Vs, double As, double J, double L){
  CalcCanShu out;
  const double PI=M_PI;

  // Ported directly from C#: this case handles final acceleration ae != 0
  double T1 = (Ve - Vs) / Ae - PI * (2 * Ae - sq(As) / Ae) / (4 * J) - PI * (Ae - ae) / (4 * J);
  if (T1 < 0){
    T1=0;
    Ae = std::sqrt(2*J*(Ve - Vs)/PI + (sq(As)+sq(ae))/2);
  }

  if (As >= Ae && As != 0){
    return CaseFour(Ve,Ae,Vs,As,J,L);
  }

  double V1 = Vs + (sq(Ae) - sq(As)) * PI / (4*J);
  double V2 = V1 + Ae*T1;
  double V3 = V2 + PI*sq(Ae)/(4*J);
  double V4 = V3 + (Ae - ae)*PI/(4*J);

  double S1 = (Vs * PI * (Ae - As) / (2 * J)) + sq(PI) * As * sq(Ae - As) / (8 * sq(J)) + std::pow(Ae - As, 3) * (sq(PI) / 4 - 1) / (4 * sq(J));
  double S2 = S1 + V1*T1 + sq(T1)*Ae/2;
  double S3 = S2 + PI * V2 * Ae / (2 * J) + std::pow(Ae, 3) * (sq(PI)/4 + 1) / (4*sq(J));
  double S4 = S3 + PI * V3 * (Ae - ae) / (2*J) + std::pow(Ae-ae,3) * (sq(PI)/4 - 1) / (4*sq(J));

  double T2 = (L - S4) / V4;
  if (T2 < 0) return CaseFour(Ve,Ae,Vs,As,J,L);

  double t1 = PI*(Ae-As)/(2*J);
  double t2 = T1;
  double t3 = PI*Ae/(2*J);
  double t4 = PI*(Ae-ae)/(2*J) + T2;

  out.J=J;
  out.T1=T1; out.T2=T2;
  out.t1=t1; out.t2=t2; out.t3=t3; out.t4=t4;
  out.Js = J/(Ae-As);
  out.Je = J/Ae;
  out.vs=Vs; out.ve=Ve;
  out.ae=ae;
  out.Ae_return=Ae;
  out.As_return=As;
  out.disCase=3;
  return out;
}

CalcCanShu Sin2Acceleration::CaseFour(double Ve, double Ae, double Vs, double As, double J, double L){
  // Short move: solve for peak accel such that displacement L matches without cruise.
  CalcCanShu out;
  const double PI=M_PI;

  // derive cubic in Ae (ported strategy used in C# with MyMath::FindRoot3)
  // We follow C# implementation structure (simplified but consistent): binary on Ae in [eps, max]
  double Ae_low = std::max(1e-6, std::max(std::abs(As), 1e-6));
  double Ae_high = std::max(Ae, Ae_low*10);
  auto S_total = [&](double Ae_try)->double{
    double T1 = (Ve - Vs) / Ae_try - PI * (2 * Ae_try - sq(As) / Ae_try) / (4 * J);
    if (T1 < 0) T1 = 0;
    double V1 = Vs + (sq(Ae_try) - sq(As)) * PI / (4*J);
    double V2 = V1 + Ae_try*T1;
    double S1 = (Vs * PI * (Ae_try - As) / (2 * J)) + sq(PI) * As * sq(Ae_try - As) / (8 * sq(J)) + std::pow(Ae_try - As, 3) * (sq(PI) / 4 - 1) / (4 * sq(J));
    double S2 = S1 + V1*T1 + sq(T1)*Ae_try/2;
    double S3 = S2 + PI * V2 * Ae_try / (2*J) + std::pow(Ae_try,3) * (sq(PI)/4 + 1) / (4*sq(J));
    return S3; // no cruise
  };

  // expand high until S_total(high) >= L
  int guard=0;
  while(S_total(Ae_high) < L && guard++ < 40) Ae_high *= 2.0;

  // bisection for Ae_return
  for(int it=0; it<80; ++it){
    double mid = 0.5*(Ae_low + Ae_high);
    if (S_total(mid) >= L) Ae_high = mid; else Ae_low = mid;
  }
  double Ae_sol = Ae_high;

  double T1 = (Ve - Vs) / Ae_sol - PI * (2 * Ae_sol - sq(As) / Ae_sol) / (4 * J);
  if (T1 < 0) T1 = 0;

  double V1 = Vs + (sq(Ae_sol) - sq(As)) * PI / (4*J);
  double V2 = V1 + Ae_sol*T1;
  double V3 = V2 + PI*sq(Ae_sol)/(4*J);

  double S1 = (Vs * PI * (Ae_sol - As) / (2 * J)) + sq(PI) * As * sq(Ae_sol - As) / (8 * sq(J)) + std::pow(Ae_sol - As, 3) * (sq(PI) / 4 - 1) / (4 * sq(J));
  double S2 = S1 + V1*T1 + sq(T1)*Ae_sol/2;
  double S3 = S2 + PI * V2 * Ae_sol / (2*J) + std::pow(Ae_sol,3) * (sq(PI)/4 + 1) / (4*sq(J));

  double T2 = 0;
  if (V3 > 1e-12) T2 = std::max(0.0, (L - S3)/V3);

  double t1 = PI*(Ae_sol - As)/(2*J);
  double t2 = T1;
  double t3 = PI*Ae_sol/(2*J);
  double t4 = T2;

  out.J=J;
  out.T1=T1; out.T2=T2;
  out.t1=t1; out.t2=t2; out.t3=t3; out.t4=t4;
  out.Js = (Ae_sol-As!=0)? (J/(Ae_sol-As)) : 0;
  out.Je = (Ae_sol!=0)? (J/Ae_sol) : 0;
  out.vs=Vs; out.ve=Ve;
  out.ae=0;
  out.Ae_return=Ae_sol;
  out.As_return=As;
  out.disCase=4;
  return out;
}

} // namespace curvesmooth
