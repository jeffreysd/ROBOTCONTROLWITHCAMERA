
#include "param_sender.hpp"
#include "dis_calculations.hpp"
#include "spe_calculations.hpp"
#include "acc_calculations.hpp"
#include <fstream>
#include <algorithm>
#include <cmath>

namespace curvesmooth {

std::vector<std::vector<double>> ParamSender::DisInterpolation2(double Ts,
                                                                const std::vector<double>& L,
                                                                const std::vector<CalcCanShu>& param,
                                                                std::vector<double>& listOfTime,
                                                                std::vector<double>& listOfSi,
                                                                std::vector<double>& listOfViCF,
                                                                std::vector<double>& listOfAccCF,
                                                                std::vector<double>& listOfViQD,
                                                                std::vector<double>& listOfAccQD)
{
  const int N = static_cast<int>(L.size());
  std::vector<std::vector<double>> siLists;
  siLists.reserve(N);

  listOfTime.clear(); listOfSi.clear();
  listOfViCF.clear(); listOfAccCF.clear();
  listOfViQD.clear(); listOfAccQD.clear();

  double DisSum = 0.0;
  double TimeSum = 0.0;

  for(int i=0;i<N;i++){
    double tTotal = param[i].t1 + param[i].t2 + param[i].t3 + param[i].t4;
    if (tTotal <= 0){
      siLists.push_back({DisSum});
      continue;
    }
    int steps = static_cast<int>(std::ceil(tTotal / Ts)) + 1;
    std::vector<double> si;
    si.reserve(steps);

    for(int k=0;k<steps;k++){
      double t = std::min(tTotal, k*Ts);
      double s_local=0, v_local=0, a_local=0;
      int dc = param[i].disCase;
      if (dc < 100){
        // accel direction
        if (dc==1 || dc==3 || dc==4 || dc==14 || dc==12) {
          s_local = DisCalculations::SJiaOne(param[i], t);
          v_local = SpeCalculations::VJiaOne(param[i], t);
          a_local = AccCalculations::AJiaOne(param[i], t);
        } else if (dc==2 || dc==24) {
          s_local = DisCalculations::SJiaTwo(param[i], t);
          v_local = SpeCalculations::VJiaTwo(param[i], t);
          a_local = AccCalculations::AJiaTwo(param[i], t);
        } else {
          s_local = DisCalculations::SJiaThree(param[i], t);
          v_local = SpeCalculations::VJiaThree(param[i], t);
          a_local = AccCalculations::AJiaThree(param[i], t);
        }
      } else {
        // decel direction
        if (dc-100==1 || dc-100==3 || dc-100==4 || dc-100==14 || dc-100==12){
          s_local = DisCalculations::SJianOne(param[i], t);
          v_local = SpeCalculations::VJianOne(param[i], t);
          a_local = AccCalculations::AJianOne(param[i], t);
        } else if (dc-100==2 || dc-100==24){
          s_local = DisCalculations::SJianTwo(param[i], t);
          v_local = SpeCalculations::VJianTwo(param[i], t);
          a_local = AccCalculations::AJianTwo(param[i], t);
        } else {
          s_local = DisCalculations::SJianThree(param[i], t);
          v_local = SpeCalculations::VJianThree(param[i], t);
          a_local = AccCalculations::AJianThree(param[i], t);
        }
      }

      double s_global = DisSum + s_local;
      si.push_back(s_global);

      listOfTime.push_back(TimeSum + t);
      listOfSi.push_back(s_global);
      listOfViCF.push_back(v_local);
      listOfAccCF.push_back(a_local);

      // "QD" discrete diff outputs (approx)
      if (k>0){
        double vqd = (si.back() - si[si.size()-2]) / Ts;
        listOfViQD.push_back(vqd);
      } else {
        listOfViQD.push_back(0.0);
      }
      listOfAccQD.push_back(0.0); // fill later if needed
    }

    DisSum += L[i];
    TimeSum += tTotal;
    siLists.push_back(std::move(si));
  }

  // acc discrete
  for(size_t i=1;i<listOfViQD.size();++i){
    listOfAccQD[i] = (listOfViQD[i] - listOfViQD[i-1]) / Ts;
  }
  return siLists;
}

void ParamSender::OutputSingleCsv(const std::string& path,
                                 const std::vector<double>& time,
                                 const std::vector<double>& si,
                                 const std::vector<double>& vcf,
                                 const std::vector<double>& acf,
                                 const std::vector<double>& vqd,
                                 const std::vector<double>& aqd)
{
  std::ofstream ofs(path);
  ofs << "t,si,vcf,acf,vqd,aqd\n";
  size_t n = std::min({time.size(), si.size(), vcf.size(), acf.size(), vqd.size(), aqd.size()});
  for(size_t i=0;i<n;i++){
    ofs << time[i] << "," << si[i] << "," << vcf[i] << "," << acf[i] << "," << vqd[i] << "," << aqd[i] << "\n";
  }
}

} // namespace curvesmooth
