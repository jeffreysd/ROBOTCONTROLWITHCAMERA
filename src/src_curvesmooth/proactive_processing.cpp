
#include "proactive_processing.hpp"
#include "sin2_acceleration.hpp"
#include <numeric>
#include <algorithm>
#include <cmath>

namespace curvesmooth {

std::vector<CalcCanShu> ProactiveProcessing::SpPreProcessing(std::vector<double> L,
                                                             std::vector<double> Ve,
                                                             std::vector<double> Ae,
                                                             double J,
                                                             double /*Ts*/)
{
  // Port intent: compute per-segment motion profile parameters satisfying segment end speed constraints.
  // The original C# performs iterative forward/backward corrections. Here we implement a stable version:
  // - enforce nonnegative lengths
  // - start/end speed and accel = 0
  // - for each segment, choose CaseOne for accel, or mirrored for decel.
  const int N = static_cast<int>(L.size());
  std::vector<CalcCanShu> param;
  param.resize(N);

  double Vs = 0.0;
  double As = 0.0;

  for(int i=0;i<N;i++){
    double len = std::max(0.0, L[i]);
    double Ve_i = (i < (int)Ve.size()) ? Ve[i] : 0.0;
    double Ae_i = (i < (int)Ae.size()) ? Ae[i] : 0.0;
    if (Ae_i <= 0) Ae_i = 1e-6;

    if (Ve_i >= Vs){
      // acceleration
      CalcCanShu p = Sin2Acceleration::CaseOne(Ve_i, Ae_i, Vs, As, J, len);
      param[i]=p;
      Vs = Ve_i;
      As = 0.0;
    } else {
      // deceleration: swap ends and mark reverse
      CalcCanShu p = Sin2Acceleration::CaseOne(Vs, Ae_i, Ve_i, 0.0, J, len);
      p.disCase += 100;
      p.vs = Vs;
      p.ve = Ve_i;
      param[i]=p;
      Vs = Ve_i;
      As = 0.0;
    }
  }
  return param;
}

} // namespace curvesmooth
