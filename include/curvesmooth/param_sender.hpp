
#pragma once
#include <vector>
#include <string>
#include "calc_canshu.hpp"

namespace curvesmooth {

struct ParamSender {
  // DisInterpolation2: returns list of si arrays (per segment). Also returns flattened debug lists.
  static std::vector<std::vector<double>> DisInterpolation2(double Ts,
                                                            const std::vector<double>& L,
                                                            const std::vector<CalcCanShu>& param,
                                                            std::vector<double>& listOfTime,
                                                            std::vector<double>& listOfSi,
                                                            std::vector<double>& listOfViCF,
                                                            std::vector<double>& listOfAccCF,
                                                            std::vector<double>& listOfViQD,
                                                            std::vector<double>& listOfAccQD);

  // Simple CSV output (instead of NPOI)
  static void OutputSingleCsv(const std::string& path,
                              const std::vector<double>& time,
                              const std::vector<double>& si,
                              const std::vector<double>& vcf,
                              const std::vector<double>& acf,
                              const std::vector<double>& vqd,
                              const std::vector<double>& aqd);
};

} // namespace curvesmooth
