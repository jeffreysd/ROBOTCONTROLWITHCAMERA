#include "robot/trajectory_time_parameterizer.hpp"

#include <chrono>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <vector>

#include <ruckig/ruckig.hpp>

namespace robot {
namespace {

constexpr double kQuinticMaxVel = 1.875;
constexpr double kQuinticMaxAcc = 10.0 / std::sqrt(3.0);
constexpr double kQuinticMaxJerk = 60.0;
constexpr double kSepticMaxVel = 2.1875;
constexpr double kSepticMaxAcc = 7.513188404391613;
constexpr double kSepticMaxJerk = 52.5;
constexpr int kRuckigSamplesPerSegment = 64;

double ClampScalar(double x, double lo, double hi) {
    return std::max(lo, std::min(hi, x));
}

double ComputeQuantile(std::vector<double> values, double q) {
    if (values.empty()) {
        return 0.0;
    }
    q = ClampScalar(q, 0.0, 1.0);
    std::sort(values.begin(), values.end());
    const double idx = q * static_cast<double>(values.size() - 1);
    const std::size_t i0 = static_cast<std::size_t>(std::floor(idx));
    const std::size_t i1 = std::min(values.size() - 1, i0 + 1);
    const double w = idx - static_cast<double>(i0);
    return (1.0 - w) * values[i0] + w * values[i1];
}

double GetEnvDoubleOrDefault(const char* name, double default_value, double lo, double hi) {
    const char* raw = std::getenv(name);
    if (raw == nullptr || raw[0] == '\0') {
        return default_value;
    }
    char* end = nullptr;
    const double parsed = std::strtod(raw, &end);
    if (end == raw || !std::isfinite(parsed)) {
        return default_value;
    }
    return ClampScalar(parsed, lo, hi);
}

bool GetEnvBoolOrDefault(const char* name, bool default_value) {
    const char* raw = std::getenv(name);
    if (raw == nullptr || raw[0] == '\0') {
        return default_value;
    }
    const char c = static_cast<char>(std::tolower(static_cast<unsigned char>(raw[0])));
    return !(c == '0' || c == 'f' || c == 'n');
}

double GetSolveBudgetSeconds() {
    return GetEnvDoubleOrDefault("SIMDIAG_TIME_SOLVE_BUDGET_S", 3.0, 0.05, 30.0);
}

bool IsSolveBudgetExceeded(const std::chrono::steady_clock::time_point& start_time,
                           double budget_s) {
    if (!(budget_s > 0.0) || !std::isfinite(budget_s)) {
        return false;
    }
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - start_time).count() >
           budget_s;
}

struct CandidateQualityRank {
    int stop_violation{1};
    int monotonic_zero_crossings{std::numeric_limits<int>::max()};
    int boundary_relaxed_segments{std::numeric_limits<int>::max()};
    double monotonic_violation{std::numeric_limits<double>::infinity()};
    double velocity_flip_penalty{std::numeric_limits<double>::infinity()};
    double interior_stop_penalty{std::numeric_limits<double>::infinity()};
    double speed_floor_penalty{std::numeric_limits<double>::infinity()};
    double continuity_penalty{std::numeric_limits<double>::infinity()};
    double soft_score{std::numeric_limits<double>::infinity()};
    double total_time{std::numeric_limits<double>::infinity()};
    double velocity_scale{0.0};
};

int CompareDouble(double lhs, double rhs, double tol) {
    if (lhs + tol < rhs) {
        return -1;
    }
    if (rhs + tol < lhs) {
        return 1;
    }
    return 0;
}

bool IsCandidateRankBetter(const CandidateQualityRank& lhs,
                           const CandidateQualityRank& rhs) {
    if (lhs.stop_violation != rhs.stop_violation) {
        return lhs.stop_violation < rhs.stop_violation;
    }
    if (lhs.monotonic_zero_crossings != rhs.monotonic_zero_crossings) {
        return lhs.monotonic_zero_crossings < rhs.monotonic_zero_crossings;
    }
    if (lhs.boundary_relaxed_segments != rhs.boundary_relaxed_segments) {
        return lhs.boundary_relaxed_segments < rhs.boundary_relaxed_segments;
    }
    int c = CompareDouble(lhs.monotonic_violation, rhs.monotonic_violation, 1e-6);
    if (c != 0) {
        return c < 0;
    }
    c = CompareDouble(lhs.velocity_flip_penalty, rhs.velocity_flip_penalty, 1e-6);
    if (c != 0) {
        return c < 0;
    }
    c = CompareDouble(lhs.interior_stop_penalty, rhs.interior_stop_penalty, 1e-6);
    if (c != 0) {
        return c < 0;
    }
    c = CompareDouble(lhs.speed_floor_penalty, rhs.speed_floor_penalty, 1e-6);
    if (c != 0) {
        return c < 0;
    }
    c = CompareDouble(lhs.continuity_penalty, rhs.continuity_penalty, 1e-8);
    if (c != 0) {
        return c < 0;
    }
    c = CompareDouble(lhs.soft_score, rhs.soft_score, 1e-9);
    if (c != 0) {
        return c < 0;
    }
    c = CompareDouble(lhs.total_time, rhs.total_time, 1e-9);
    if (c != 0) {
        return c < 0;
    }
    return lhs.velocity_scale > rhs.velocity_scale + 1e-9;
}

ruckig::Synchronization ToRuckigSynchronization(RuckigSynchronizationMode mode) {
    switch (mode) {
        case RuckigSynchronizationMode::Phase:
            return ruckig::Synchronization::Phase;
        case RuckigSynchronizationMode::Time:
        default:
            return ruckig::Synchronization::Time;
    }
}

std::vector<double> BuildRuckigVelocityScaleCandidates(bool enable_knot_velocity, double max_scale) {
    if (!enable_knot_velocity || !(max_scale > 1e-9)) {
        return {0.0};
    }
    // Keep default candidate search away from ultra-low knot scales.
    // Very small scales often produce long quasi-sinusoidal speed envelopes.
    const double min_candidate_scale =
        GetEnvDoubleOrDefault("SIMDIAG_RUCKIG_MIN_KNOT_SCALE_CANDIDATE", 0.55, 0.0, 1.0);
    const bool allow_zero_scale =
        GetEnvBoolOrDefault("SIMDIAG_RUCKIG_ALLOW_ZERO_KNOT_SCALE", false);
    const std::array<double, 14> base{
        {1.0, 0.90, 0.80, 0.70, 0.60, 0.55, 0.50, 0.40, 0.30, 0.22, 0.15, 0.10, 0.05, 0.0}};
    std::vector<double> out;
    out.reserve(base.size());
    for (double scale : base) {
        if (scale <= 1e-12 && !allow_zero_scale) {
            continue;
        }
        if (scale > 1e-12 && scale + 1e-9 < min_candidate_scale) {
            continue;
        }
        if (scale <= max_scale + 1e-9 || scale <= 1e-12) {
            if (out.empty() || std::abs(out.back() - scale) > 1e-9) {
                out.push_back(scale);
            }
        }
    }
    if (out.empty()) {
        out.push_back(allow_zero_scale ? 0.0 : std::max(0.05, std::min(0.10, max_scale)));
    } else if (allow_zero_scale && std::abs(out.back()) > 1e-12) {
        out.push_back(0.0);
    }
    return out;
}

double RequiredDurationForProfile(double abs_delta,
                                  double v_max,
                                  double a_max,
                                  double j_max,
                                  const TimeParameterizerConfig& cfg,
                                  double vel_coeff,
                                  double acc_coeff,
                                  double jerk_coeff,
                                  double* v_ratio,
                                  double* a_ratio,
                                  double* j_ratio) {
    if (!(abs_delta >= 0.0) || !std::isfinite(abs_delta)) {
        return std::numeric_limits<double>::infinity();
    }
    double T = cfg.min_segment_duration_s;
    if (abs_delta <= 1e-15) {
        if (v_ratio) *v_ratio = 0.0;
        if (a_ratio) *a_ratio = 0.0;
        if (j_ratio) *j_ratio = 0.0;
        return T;
    }

    if (v_max > 0.0 && std::isfinite(v_max)) {
        T = std::max(T, vel_coeff * abs_delta / v_max);
    }
    if (a_max > 0.0 && std::isfinite(a_max)) {
        T = std::max(T, std::sqrt(acc_coeff * abs_delta / a_max));
    }
    if (j_max > 0.0 && std::isfinite(j_max)) {
        T = std::max(T, std::cbrt(jerk_coeff * abs_delta / j_max));
    }
    T *= cfg.segment_safety_scale;

    if (v_ratio) {
        *v_ratio = (v_max > 0.0) ? (vel_coeff * abs_delta / T) / v_max : 0.0;
    }
    if (a_ratio) {
        *a_ratio = (a_max > 0.0) ? (acc_coeff * abs_delta / (T * T)) / a_max : 0.0;
    }
    if (j_ratio) {
        *j_ratio = (j_max > 0.0) ? (jerk_coeff * abs_delta / (T * T * T)) / j_max : 0.0;
    }
    return T;
}

std::string RuckigResultToString(ruckig::Result result) {
    switch (result) {
        case ruckig::Working:
            return "Working";
        case ruckig::Finished:
            return "Finished";
        case ruckig::Error:
            return "Error";
        case ruckig::ErrorInvalidInput:
            return "ErrorInvalidInput";
        case ruckig::ErrorTrajectoryDuration:
            return "ErrorTrajectoryDuration";
        case ruckig::ErrorPositionalLimits:
            return "ErrorPositionalLimits";
        case ruckig::ErrorZeroLimits:
            return "ErrorZeroLimits";
        case ruckig::ErrorExecutionTimeCalculation:
            return "ErrorExecutionTimeCalculation";
        case ruckig::ErrorSynchronizationCalculation:
            return "ErrorSynchronizationCalculation";
    }
    return "Unknown";
}

void CopyEigenToStd(const Eigen::VectorXd& src, std::vector<double>* dst) {
    dst->resize(src.size());
    for (int i = 0; i < src.size(); ++i) {
        (*dst)[i] = src[i];
    }
}

Eigen::VectorXd CopyStdToEigen(const std::vector<double>& src) {
    Eigen::VectorXd out(static_cast<int>(src.size()));
    for (std::size_t i = 0; i < src.size(); ++i) {
        out[static_cast<Eigen::Index>(i)] = src[i];
    }
    return out;
}

struct RuckigSampleState {
    std::vector<double> q;
    std::vector<double> dq;
    std::vector<double> ddq;
};

bool SampleRuckigStateAt(const ruckig::Trajectory<0>& trajectory,
                         int dof,
                         double t_s,
                         RuckigSampleState* out,
                         std::string* error) {
    if (out == nullptr) {
        if (error) *error = "SampleRuckigStateAt output pointer is null.";
        return false;
    }
    out->q.assign(static_cast<std::size_t>(dof), 0.0);
    out->dq.assign(static_cast<std::size_t>(dof), 0.0);
    out->ddq.assign(static_cast<std::size_t>(dof), 0.0);
    try {
        trajectory.at_time(t_s, out->q, out->dq, out->ddq);
    } catch (const std::exception& ex) {
        if (error) *error = std::string("Ruckig state sampling failed: ") + ex.what();
        return false;
    }
    return true;
}

double MaxAbsDiff(const std::vector<double>& lhs, const std::vector<double>& rhs) {
    if (lhs.size() != rhs.size()) {
        return std::numeric_limits<double>::infinity();
    }
    double out = 0.0;
    for (std::size_t i = 0; i < lhs.size(); ++i) {
        out = std::max(out, std::abs(lhs[i] - rhs[i]));
    }
    return out;
}

double MaxAbsDiff(const std::vector<double>& lhs, const Eigen::VectorXd& rhs) {
    if (lhs.size() != static_cast<std::size_t>(rhs.size())) {
        return std::numeric_limits<double>::infinity();
    }
    double out = 0.0;
    for (std::size_t i = 0; i < lhs.size(); ++i) {
        out = std::max(out, std::abs(lhs[i] - rhs[static_cast<Eigen::Index>(i)]));
    }
    return out;
}

using SepticCoeffMatrix = Eigen::Matrix<double, 8, Eigen::Dynamic>;

bool BuildSepticCoefficients(const Eigen::VectorXd& q0,
                             const Eigen::VectorXd& q1,
                             const Eigen::VectorXd& dq0,
                             const Eigen::VectorXd& dq1,
                             const Eigen::VectorXd& ddq0,
                             const Eigen::VectorXd& ddq1,
                             double duration_s,
                             SepticCoeffMatrix* coeffs,
                             std::string* error) {
    if (coeffs == nullptr) {
        if (error) *error = "BuildSepticCoefficients output pointer is null.";
        return false;
    }
    const int dof = q0.size();
    if (q1.size() != dof || dq0.size() != dof || dq1.size() != dof || ddq0.size() != dof || ddq1.size() != dof) {
        if (error) *error = "BuildSepticCoefficients size mismatch.";
        return false;
    }
    if (!(duration_s > 0.0) || !std::isfinite(duration_s)) {
        if (error) *error = "BuildSepticCoefficients duration must be > 0.";
        return false;
    }

    Eigen::Matrix4d A;
    A << 1.0, 1.0, 1.0, 1.0,
         4.0, 5.0, 6.0, 7.0,
         12.0, 20.0, 30.0, 42.0,
         24.0, 60.0, 120.0, 210.0;
    const Eigen::FullPivLU<Eigen::Matrix4d> lu(A);
    if (!lu.isInvertible()) {
        if (error) *error = "Septic coefficient system is singular.";
        return false;
    }

    coeffs->resize(8, dof);
    const double T = duration_s;
    const double T2 = T * T;
    const double T3 = T2 * T;
    for (int j = 0; j < dof; ++j) {
        Eigen::Matrix<double, 8, 1> c = Eigen::Matrix<double, 8, 1>::Zero();
        c[0] = q0[j];
        c[1] = dq0[j] * T;
        c[2] = 0.5 * ddq0[j] * T2;
        c[3] = 0.0;  // jerk at knots is constrained to zero for C3 continuity.

        Eigen::Vector4d b;
        b[0] = q1[j] - (c[0] + c[1] + c[2] + c[3]);
        b[1] = dq1[j] * T - (c[1] + 2.0 * c[2] + 3.0 * c[3]);
        b[2] = ddq1[j] * T2 - (2.0 * c[2] + 6.0 * c[3]);
        b[3] = -6.0 * c[3];
        c.segment<4>(4) = lu.solve(b);
        coeffs->col(j) = c;
    }
    return true;
}

void EvaluateSepticCoefficientsAt(const SepticCoeffMatrix& coeffs,
                                  double duration_s,
                                  double local_time_s,
                                  Eigen::VectorXd* q,
                                  Eigen::VectorXd* dq,
                                  Eigen::VectorXd* ddq,
                                  Eigen::VectorXd* dddq) {
    const double t = ClampScalar(local_time_s, 0.0, duration_s);
    const double tau = t / duration_s;
    const double tau2 = tau * tau;
    const double tau3 = tau2 * tau;
    const double tau4 = tau3 * tau;
    const double tau5 = tau4 * tau;
    const double tau6 = tau5 * tau;
    const double T = duration_s;
    const double T2 = T * T;
    const double T3 = T2 * T;

    const int dof = coeffs.cols();
    q->resize(dof);
    dq->resize(dof);
    ddq->resize(dof);
    dddq->resize(dof);
    for (int j = 0; j < dof; ++j) {
        const auto c = coeffs.col(j);
        (*q)[j] =
            c[0] + c[1] * tau + c[2] * tau2 + c[3] * tau3 + c[4] * tau4 + c[5] * tau5 + c[6] * tau6 + c[7] * tau6 * tau;
        (*dq)[j] =
            (c[1] + 2.0 * c[2] * tau + 3.0 * c[3] * tau2 + 4.0 * c[4] * tau3 +
             5.0 * c[5] * tau4 + 6.0 * c[6] * tau5 + 7.0 * c[7] * tau6) / T;
        (*ddq)[j] =
            (2.0 * c[2] + 6.0 * c[3] * tau + 12.0 * c[4] * tau2 + 20.0 * c[5] * tau3 +
             30.0 * c[6] * tau4 + 42.0 * c[7] * tau5) / T2;
        (*dddq)[j] =
            (6.0 * c[3] + 24.0 * c[4] * tau + 60.0 * c[5] * tau2 + 120.0 * c[6] * tau3 +
             210.0 * c[7] * tau4) / T3;
    }
}

std::vector<Eigen::VectorXd> EstimateKnotVelocities(const std::vector<QModel>& knots,
                                                    const JointLimits& limits,
                                                    double safety_scale,
                                                    const std::vector<double>* segment_durations = nullptr) {
    std::vector<Eigen::VectorXd> velocities(knots.size(), Eigen::VectorXd::Zero(knots.front().size()));
    if (knots.size() < 3) {
        return velocities;
    }

    auto segment_dt = [&](std::size_t seg_idx) {
        if (segment_durations != nullptr &&
            segment_durations->size() + 1 == knots.size() &&
            seg_idx < segment_durations->size()) {
            return std::max(1e-4, (*segment_durations)[seg_idx]);
        }
        return 1.0;
    };

    for (std::size_t i = 1; i + 1 < knots.size(); ++i) {
        Eigen::VectorXd v = Eigen::VectorXd::Zero(knots[i].size());
        const double T_prev = segment_dt(i - 1);
        const double T_next = segment_dt(i);
        for (int j = 0; j < knots[i].v.size(); ++j) {
            const double delta_prev = knots[i].v[j] - knots[i - 1].v[j];
            const double delta_next = knots[i + 1].v[j] - knots[i].v[j];
            if (std::abs(delta_prev) <= 1e-9 || std::abs(delta_next) <= 1e-9) {
                continue;
            }
            const double s_prev = delta_prev / T_prev;
            const double s_next = delta_next / T_next;
            if (s_prev * s_next <= 0.0) {
                continue;
            }

            const double signed_dir = (s_prev > 0.0) ? 1.0 : -1.0;
            const double abs_prev = std::abs(s_prev);
            const double abs_next = std::abs(s_next);
            const double expected = std::min(abs_prev, abs_next);

            // Weighted harmonic mean (monotone cubic style): anticipates next segment,
            // avoids locally greedy near-stop knot speeds.
            const double w_prev = 2.0 * T_next + T_prev;
            const double w_next = T_next + 2.0 * T_prev;
            const double denom =
                w_prev / std::max(1e-9, abs_prev) + w_next / std::max(1e-9, abs_next);
            double v_abs = (w_prev + w_next) / std::max(1e-9, denom);

            const double v_floor = 0.35 * expected;
            double v_cap = 1.20 * expected;
            const double vmax = limits.v_max[j] / std::max(1.0, safety_scale);
            if (vmax > 1e-9 && std::isfinite(vmax)) {
                v_cap = std::min(v_cap, 0.88 * vmax);
            }

            const double amax = limits.a_max[j] / std::max(1.0, safety_scale);
            if (amax > 1e-9 && std::isfinite(amax)) {
                const double ub_prev = abs_prev + 0.90 * amax * T_prev;
                const double ub_next = abs_next + 0.90 * amax * T_next;
                const double lb_prev = std::max(0.0, abs_prev - 0.90 * amax * T_prev);
                const double lb_next = std::max(0.0, abs_next - 0.90 * amax * T_next);
                const double dyn_lb = std::max(lb_prev, lb_next);
                const double dyn_ub = std::min(ub_prev, ub_next);
                const double lb = std::max(v_floor, dyn_lb);
                const double ub = std::max(lb, std::min(v_cap, dyn_ub));
                v_abs = ClampScalar(v_abs, lb, ub);
            } else {
                v_abs = ClampScalar(v_abs, v_floor, std::max(v_floor, v_cap));
            }

            if (!std::isfinite(v_abs) || v_abs <= 1e-9) {
                continue;
            }
            v[j] = signed_dir * v_abs;
        }
        velocities[i] = std::move(v);
    }

    return velocities;
}

std::vector<Eigen::VectorXd> EstimateKnotAccelerations(
    const std::vector<QModel>& knots,
    const std::vector<Eigen::VectorXd>& knot_velocities,
    const JointLimits& limits,
    double safety_scale,
    const std::vector<double>* segment_durations = nullptr) {
    std::vector<Eigen::VectorXd> accelerations(knots.size(), Eigen::VectorXd::Zero(knots.front().size()));
    if (knots.size() < 3 || knot_velocities.size() != knots.size()) {
        return accelerations;
    }

    auto segment_dt = [&](std::size_t seg_idx) {
        if (segment_durations != nullptr &&
            segment_durations->size() + 1 == knots.size() &&
            seg_idx < segment_durations->size()) {
            return std::max(1e-4, (*segment_durations)[seg_idx]);
        }
        return 1.0;
    };

    const double safety = std::max(1.0, safety_scale);
    for (std::size_t i = 1; i + 1 < knots.size(); ++i) {
        const double T_prev = segment_dt(i - 1);
        const double T_next = segment_dt(i);
        for (int j = 0; j < knots[i].size(); ++j) {
            const double prev_delta = knots[i].v[j] - knots[i - 1].v[j];
            const double next_delta = knots[i + 1].v[j] - knots[i].v[j];
            if (std::abs(prev_delta) <= 1e-9 || std::abs(next_delta) <= 1e-9 ||
                prev_delta * next_delta <= 0.0) {
                continue;
            }

            const double v_prev = knot_velocities[i - 1][j];
            const double v_mid = knot_velocities[i][j];
            const double v_next = knot_velocities[i + 1][j];
            const double a_prev = (v_mid - v_prev) / T_prev;
            const double a_next = (v_next - v_mid) / T_next;

            double a = 0.0;
            if (a_prev * a_next >= 0.0) {
                const double w_prev = T_next;
                const double w_next = T_prev;
                const double w_sum = std::max(1e-9, w_prev + w_next);
                a = (w_prev * a_prev + w_next * a_next) / w_sum;
            } else {
                // Avoid injecting acceleration sign flips at interior knots.
                a = 0.0;
            }

            double a_cap = std::numeric_limits<double>::infinity();
            if (j < limits.a_max.size() && limits.a_max[j] > 1e-9 && std::isfinite(limits.a_max[j])) {
                a_cap = 0.82 * limits.a_max[j] / safety;
                a = ClampScalar(a, -a_cap, a_cap);
            }

            if (j < limits.j_max.size() && limits.j_max[j] > 1e-9 && std::isfinite(limits.j_max[j])) {
                const double j_cap = 0.88 * limits.j_max[j] / safety;
                const double lo_prev = a_prev - j_cap * T_prev;
                const double hi_prev = a_prev + j_cap * T_prev;
                const double lo_next = a_next - j_cap * T_next;
                const double hi_next = a_next + j_cap * T_next;
                double lo = std::max(lo_prev, lo_next);
                double hi = std::min(hi_prev, hi_next);
                if (std::isfinite(a_cap)) {
                    lo = std::max(lo, -a_cap);
                    hi = std::min(hi, a_cap);
                }
                if (hi >= lo) {
                    a = ClampScalar(a, lo, hi);
                }
            }

            if (!std::isfinite(a)) {
                continue;
            }
            accelerations[i][j] = a;
        }
    }

    return accelerations;
}

std::vector<double> BuildSegmentDurationSeedFromDisplacement(const std::vector<QModel>& knots,
                                                             const JointLimits& limits,
                                                             const TimeParameterizerConfig& cfg,
                                                             double safety_scale) {
    std::vector<double> seed;
    if (knots.size() < 2) {
        return seed;
    }
    seed.resize(knots.size() - 1, std::max(1e-6, cfg.min_segment_duration_s));
    for (std::size_t i = 1; i < knots.size(); ++i) {
        const Eigen::VectorXd delta = knots[i].v - knots[i - 1].v;
        double seg_T = std::max(1e-6, cfg.min_segment_duration_s);
        for (int j = 0; j < delta.size(); ++j) {
            const double vmax = limits.v_max[j] / std::max(1.0, safety_scale);
            if (!(vmax > 1e-9)) {
                continue;
            }
            seg_T = std::max(seg_T, std::abs(delta[j]) / (0.55 * vmax));
        }
        seed[i - 1] = seg_T;
    }
    return seed;
}

std::vector<double> BuildSegmentDurationSeedFromPreferred(const std::vector<double>& preferred_durations,
                                                          const TimeParameterizerConfig& cfg) {
    std::vector<double> seed;
    if (preferred_durations.empty()) {
        return seed;
    }
    seed.reserve(preferred_durations.size());
    for (double d : preferred_durations) {
        if (!std::isfinite(d) || d <= 0.0) {
            return {};
        }
        seed.push_back(std::max({1e-4, cfg.min_segment_duration_s, d}));
    }
    return seed;
}

std::vector<double> BlendDurationSeeds(const std::vector<double>& base_seed,
                                       const std::vector<double>& preferred_seed,
                                       double preferred_weight) {
    if (base_seed.size() != preferred_seed.size() || base_seed.empty()) {
        return base_seed;
    }
    const double w = ClampScalar(preferred_weight, 0.0, 1.0);
    if (w <= 1e-6) {
        return base_seed;
    }
    std::vector<double> blended(base_seed.size(), 0.0);
    double base_total = 0.0;
    double blended_total = 0.0;
    for (std::size_t i = 0; i < base_seed.size(); ++i) {
        base_total += base_seed[i];
        blended[i] = (1.0 - w) * base_seed[i] + w * preferred_seed[i];
        blended[i] = std::max(1e-4, blended[i]);
        blended_total += blended[i];
    }
    if (base_total > 1e-9 && blended_total > 1e-9) {
        const double scale = base_total / blended_total;
        for (double& d : blended) {
            d = std::max(1e-4, d * scale);
        }
    }
    return blended;
}

void ApplyGlobalDurationSeedLookahead(const std::vector<QModel>& knots,
                                      const JointLimits& limits,
                                      double safety_scale,
                                      const TimeParameterizerConfig& cfg,
                                      std::vector<double>* segment_durations) {
    if (segment_durations == nullptr || knots.size() < 3 ||
        segment_durations->size() + 1 != knots.size()) {
        return;
    }
    if (!GetEnvBoolOrDefault("SIMDIAG_RUCKIG_GLOBAL_DURATION_LOOKAHEAD_ENABLE", false)) {
        return;
    }

    const int dof = knots.front().size();
    if (dof <= 0) {
        return;
    }
    const double safety = std::max(1.0, safety_scale);
    const double motion_threshold = GetEnvDoubleOrDefault(
        "SIMDIAG_RUCKIG_GLOBAL_DURATION_MOTION_THRESHOLD", 2e-4, 1e-8, 1e-1);
    const int smooth_iters = static_cast<int>(GetEnvDoubleOrDefault(
        "SIMDIAG_RUCKIG_GLOBAL_DURATION_SMOOTH_ITERS", 3.0, 1.0, 16.0));
    const double accel_margin = GetEnvDoubleOrDefault(
        "SIMDIAG_RUCKIG_GLOBAL_DURATION_ACCEL_MARGIN", 0.90, 0.10, 1.00);
    const double min_speed_floor_ratio = GetEnvDoubleOrDefault(
        "SIMDIAG_RUCKIG_GLOBAL_DURATION_SPEED_FLOOR_RATIO", 0.70, 0.0, 0.98);
    const double min_dt_scale = GetEnvDoubleOrDefault(
        "SIMDIAG_RUCKIG_GLOBAL_DURATION_MIN_DT_SCALE", 0.60, 0.10, 1.00);
    const double max_dt_scale = GetEnvDoubleOrDefault(
        "SIMDIAG_RUCKIG_GLOBAL_DURATION_MAX_DT_SCALE", 1.80, 1.0, 6.0);

    std::vector<double> vmax_eff(static_cast<std::size_t>(dof), 1.0);
    std::vector<double> amax_eff(static_cast<std::size_t>(dof), std::numeric_limits<double>::infinity());
    for (int j = 0; j < dof; ++j) {
        if (j < limits.v_max.size() && limits.v_max[j] > 1e-9 && std::isfinite(limits.v_max[j])) {
            vmax_eff[static_cast<std::size_t>(j)] = limits.v_max[j] / safety;
        }
        if (j < limits.a_max.size() && limits.a_max[j] > 1e-9 && std::isfinite(limits.a_max[j])) {
            amax_eff[static_cast<std::size_t>(j)] = accel_margin * limits.a_max[j] / safety;
        }
    }

    const std::size_t n_seg = segment_durations->size();
    std::vector<double> dt_orig = *segment_durations;
    std::vector<double> seg_len(n_seg, 0.0);
    std::vector<double> seg_speed(n_seg, 0.0);
    std::vector<Eigen::VectorXd> seg_dir_norm(n_seg, Eigen::VectorXd::Zero(dof));
    for (std::size_t k = 0; k < n_seg; ++k) {
        const Eigen::VectorXd dq = knots[k + 1].v - knots[k].v;
        Eigen::VectorXd norm_vec = Eigen::VectorXd::Zero(dof);
        for (int j = 0; j < dof; ++j) {
            const double vj = std::max(1e-9, vmax_eff[static_cast<std::size_t>(j)]);
            norm_vec[j] = dq[j] / vj;
        }
        const double len = norm_vec.norm();
        seg_len[k] = len;
        if (std::isfinite(len) && len > motion_threshold) {
            seg_dir_norm[k] = norm_vec / len;
            const double dt = std::max(1e-6, (*segment_durations)[k]);
            seg_speed[k] = len / dt;
        } else {
            seg_dir_norm[k].setZero();
            seg_speed[k] = 0.0;
        }
    }

    std::vector<double> nonzero_speed;
    nonzero_speed.reserve(n_seg);
    for (double v : seg_speed) {
        if (std::isfinite(v) && v > 1e-8) {
            nonzero_speed.push_back(v);
        }
    }
    if (nonzero_speed.size() < 3) {
        return;
    }

    std::vector<double> speed_target = seg_speed;
    for (int it = 0; it < smooth_iters; ++it) {
        std::vector<double> sm = speed_target;
        for (std::size_t k = 0; k < n_seg; ++k) {
            const double prev = speed_target[(k == 0) ? k : (k - 1)];
            const double curr = speed_target[k];
            const double next = speed_target[(k + 1 < n_seg) ? (k + 1) : k];
            sm[k] = 0.20 * prev + 0.60 * curr + 0.20 * next;
        }
        speed_target.swap(sm);
    }

    const double cruise_ref = ComputeQuantile(nonzero_speed, 0.70);
    const double speed_floor = min_speed_floor_ratio * std::max(1e-8, cruise_ref);
    if (n_seg >= 6 && speed_floor > 1e-8) {
        for (std::size_t k = 2; k + 2 < n_seg; ++k) {
            if (seg_len[k] > motion_threshold) {
                speed_target[k] = std::max(speed_target[k], speed_floor);
            }
        }
    }

    double norm_acc_cap = std::numeric_limits<double>::infinity();
    for (int j = 0; j < dof; ++j) {
        const double vmax = std::max(1e-9, vmax_eff[static_cast<std::size_t>(j)]);
        const double amax = amax_eff[static_cast<std::size_t>(j)];
        if (!(std::isfinite(amax) && amax > 1e-9)) {
            continue;
        }
        norm_acc_cap = std::min(norm_acc_cap, amax / vmax);
    }
    if (std::isfinite(norm_acc_cap) && norm_acc_cap > 1e-9 && n_seg >= 2) {
        for (std::size_t k = 1; k < n_seg; ++k) {
            const double dt_mid = std::max(1e-6, 0.5 * ((*segment_durations)[k - 1] + (*segment_durations)[k]));
            const double dv = norm_acc_cap * dt_mid;
            speed_target[k] = ClampScalar(speed_target[k], speed_target[k - 1] - dv, speed_target[k - 1] + dv);
        }
        for (std::size_t k = n_seg - 1; k > 0; --k) {
            const double dt_mid = std::max(1e-6, 0.5 * ((*segment_durations)[k - 1] + (*segment_durations)[k]));
            const double dv = norm_acc_cap * dt_mid;
            speed_target[k - 1] = ClampScalar(speed_target[k - 1], speed_target[k] - dv, speed_target[k] + dv);
        }
    }

    double total_before = 0.0;
    double total_after = 0.0;
    for (std::size_t k = 0; k < n_seg; ++k) {
        total_before += (*segment_durations)[k];
        const double len = seg_len[k];
        if (!(len > motion_threshold) || !std::isfinite(len)) {
            (*segment_durations)[k] = std::max(cfg.min_segment_duration_s, dt_orig[k]);
            total_after += (*segment_durations)[k];
            continue;
        }
        const double speed = std::max(1e-8, speed_target[k]);
        double dt_new = len / speed;
        const double dt_lo = std::max(cfg.min_segment_duration_s, min_dt_scale * dt_orig[k]);
        const double dt_hi = std::max(dt_lo, max_dt_scale * dt_orig[k]);
        dt_new = ClampScalar(dt_new, dt_lo, dt_hi);
        (*segment_durations)[k] = dt_new;
        total_after += dt_new;
    }
    if (total_before > 1e-8 && total_after > 1e-8) {
        const double renorm = total_before / total_after;
        for (std::size_t k = 0; k < n_seg; ++k) {
            (*segment_durations)[k] = std::max(cfg.min_segment_duration_s, (*segment_durations)[k] * renorm);
        }
    }
}

void ApplyLookaheadKnotVelocityFloor(const std::vector<QModel>& knots,
                                     const std::vector<double>& segment_durations,
                                     const JointLimits& limits,
                                     double velocity_cap_scale,
                                     std::vector<Eigen::VectorXd>* knot_velocities) {
    if (knot_velocities == nullptr || knots.size() < 3 || knot_velocities->size() != knots.size() ||
        segment_durations.size() + 1 != knots.size()) {
        return;
    }
    constexpr double kMotionThreshold = 1e-4;
    const double expected_speed_threshold = GetEnvDoubleOrDefault(
        "SIMDIAG_RUCKIG_LOOKAHEAD_SPEED_THRESHOLD", 2.5e-3, 1e-5, 0.2);
    const double floor_ratio = GetEnvDoubleOrDefault(
        "SIMDIAG_RUCKIG_LOOKAHEAD_FLOOR_RATIO", 0.10, 0.10, 0.95);
    const double cap_scale = ClampScalar(velocity_cap_scale, 0.08, 1.0);
    for (std::size_t i = 1; i + 1 < knots.size(); ++i) {
        const double prev_T = std::max(1e-6, segment_durations[i - 1]);
        const double next_T = std::max(1e-6, segment_durations[i]);
        for (int j = 0; j < knots[i].size(); ++j) {
            const double prev_delta = knots[i].v[j] - knots[i - 1].v[j];
            const double next_delta = knots[i + 1].v[j] - knots[i].v[j];
            if (std::abs(prev_delta) < kMotionThreshold ||
                std::abs(next_delta) < kMotionThreshold ||
                prev_delta * next_delta <= 0.0) {
                continue;
            }
            const double preferred_sign = (prev_delta >= 0.0) ? 1.0 : -1.0;
            const double expected_speed =
                std::min(std::abs(prev_delta) / prev_T, std::abs(next_delta) / next_T);
            if (!(expected_speed > expected_speed_threshold)) {
                continue;
            }

            const double joint_cap =
                (j < limits.v_max.size() && limits.v_max[j] > 0.0)
                    ? (cap_scale * limits.v_max[j])
                    : (0.9 * expected_speed);
            const double max_speed = std::max(0.0, std::min(0.90 * expected_speed, joint_cap));
            const double floor_speed = floor_ratio * expected_speed;
            if (!(max_speed > floor_speed + 1e-8)) {
                continue;
            }

            const double current = (*knot_velocities)[i][j];
            const double current_abs =
                (std::abs(current) > 1e-10 && ((current >= 0.0) ? 1.0 : -1.0) == preferred_sign)
                    ? std::abs(current)
                    : 0.0;
            const double shaped = std::min(max_speed, std::max(floor_speed, current_abs));
            (*knot_velocities)[i][j] = preferred_sign * shaped;
        }
    }
}

double GetRuckigDiscreteControlDtSeconds() {
    // Default to continuous-duration solve. Discrete RT-grid rollout is opt-in via env.
    return GetEnvDoubleOrDefault("SIMDIAG_RUCKIG_DISCRETE_DT_S", 0.0, 0.0, 0.05);
}

double GetRuckigBoundaryStateMargin() {
    // Keep boundary states slightly inside hard limits to avoid floating-point
    // edge hits in Ruckig input validation near saturation.
    return GetEnvDoubleOrDefault("SIMDIAG_RUCKIG_BOUNDARY_MARGIN", 0.995, 0.90, 1.0);
}

void ConfigureRuckigDurationDiscretization(ruckig::InputParameter<0>* input,
                                           double discrete_dt_s) {
    if (input == nullptr) {
        return;
    }
    if (discrete_dt_s > 1e-6) {
        input->duration_discretization = ruckig::DurationDiscretization::Discrete;
    } else {
        input->duration_discretization = ruckig::DurationDiscretization::Continuous;
    }
}

bool ValidateRuckigInputWithPolicy(const ruckig::Ruckig<0>& otg,
                                   const ruckig::InputParameter<0>& input) {
    const bool validate_current =
        GetEnvBoolOrDefault("SIMDIAG_RUCKIG_VALIDATE_CURRENT_STATE", true);
    return otg.validate_input(input, validate_current, true);
}

struct RuckigUpdateRolloutDiag {
    bool ran{false};
    bool finished{false};
    int steps{0};
    int new_calculations{0};
    double calc_us_sum{0.0};
    double calc_us_max{0.0};
};

bool RunRuckigUpdateRollout(const ruckig::InputParameter<0>& seed_input,
                            int dof,
                            double control_dt_s,
                            RuckigUpdateRolloutDiag* diag,
                            std::string* error) {
    if (diag == nullptr) {
        if (error) {
            *error = "RunRuckigUpdateRollout diag pointer is null.";
        }
        return false;
    }
    *diag = RuckigUpdateRolloutDiag();
    if (!(control_dt_s > 1e-6) || dof <= 0) {
        return true;
    }

    const int max_steps = static_cast<int>(GetEnvDoubleOrDefault(
        "SIMDIAG_RUCKIG_UPDATE_DIAG_MAX_STEPS", 200000.0, 1000.0, 5000000.0));

    ruckig::Ruckig<0> otg(static_cast<std::size_t>(dof), control_dt_s);
    ruckig::InputParameter<0> input = seed_input;
    ruckig::OutputParameter<0> output(static_cast<std::size_t>(dof));

    ruckig::Result result = ruckig::Result::Working;
    while (diag->steps < max_steps) {
        try {
            result = otg.update(input, output);
        } catch (const std::exception& ex) {
            if (error) {
                *error = std::string("Ruckig update diagnostic rollout threw: ") + ex.what();
            }
            return false;
        }
        diag->ran = true;
        ++diag->steps;
        if (output.new_calculation) {
            ++diag->new_calculations;
        }
        if (std::isfinite(output.calculation_duration)) {
            diag->calc_us_sum += std::max(0.0, output.calculation_duration);
            diag->calc_us_max = std::max(diag->calc_us_max, output.calculation_duration);
        }

        if (result == ruckig::Result::Working) {
            output.pass_to_input(input);
            continue;
        }
        diag->finished = (result == ruckig::Result::Finished);
        if (!diag->finished && error) {
            *error = "Ruckig update diagnostic rollout terminated with result=" +
                     RuckigResultToString(result);
        }
        return diag->finished;
    }

    if (error) {
        *error = "Ruckig update diagnostic rollout exceeded max steps.";
    }
    return false;
}

bool SolveRuckigSegmentTrajectory(ruckig::Ruckig<0>* otg,
                                  const ruckig::InputParameter<0>& seed_input,
                                  bool use_update_solver,
                                  ruckig::Trajectory<0>* trajectory_out,
                                  RuckigUpdateRolloutDiag* diag,
                                  std::string* error) {
    if (otg == nullptr || trajectory_out == nullptr) {
        if (error) {
            *error = "SolveRuckigSegmentTrajectory received null pointers.";
        }
        return false;
    }
    if (diag) {
        *diag = RuckigUpdateRolloutDiag();
    }

    if (!use_update_solver) {
        ruckig::Result result = ruckig::Error;
        try {
            result = otg->calculate(seed_input, *trajectory_out);
        } catch (const std::exception& ex) {
            if (error) {
                *error = std::string("Ruckig calculation threw: ") + ex.what();
            }
            return false;
        }
        if (result < 0) {
            if (error) {
                *error = "Ruckig calculation failed with result=" + RuckigResultToString(result);
            }
            return false;
        }
        return true;
    }

    ruckig::InputParameter<0> input = seed_input;
    ruckig::OutputParameter<0> output(seed_input.current_position.size());
    const int max_steps = static_cast<int>(GetEnvDoubleOrDefault(
        "SIMDIAG_RUCKIG_UPDATE_SOLVER_MAX_STEPS", 200000.0, 1000.0, 5000000.0));

    ruckig::Result result = ruckig::Result::Working;
    int steps = 0;
    while (steps < max_steps) {
        try {
            result = otg->update(input, output);
        } catch (const std::exception& ex) {
            if (error) {
                *error = std::string("Ruckig update solver threw: ") + ex.what();
            }
            return false;
        }
        ++steps;
        if (diag) {
            diag->ran = true;
            diag->steps = steps;
            if (output.new_calculation) {
                ++diag->new_calculations;
            }
            if (std::isfinite(output.calculation_duration)) {
                diag->calc_us_sum += std::max(0.0, output.calculation_duration);
                diag->calc_us_max = std::max(diag->calc_us_max, output.calculation_duration);
            }
        }

        if (result == ruckig::Result::Working) {
            output.pass_to_input(input);
            continue;
        }
        if (result != ruckig::Result::Finished) {
            if (error) {
                *error = "Ruckig update solver terminated with result=" + RuckigResultToString(result);
            }
            return false;
        }
        if (diag) {
            diag->finished = true;
        }
        *trajectory_out = output.trajectory;
        return true;
    }

    if (error) {
        *error = "Ruckig update solver exceeded max steps.";
    }
    return false;
}

void ApplyGlobalKnotVelocityLookahead(const std::vector<QModel>& knots,
                                      const std::vector<double>& segment_durations,
                                      const JointLimits& limits,
                                      double safety_scale,
                                      std::vector<Eigen::VectorXd>* knot_velocities) {
    if (knot_velocities == nullptr || knots.size() < 3 || knot_velocities->size() != knots.size() ||
        segment_durations.size() + 1 != knots.size()) {
        return;
    }
    const double motion_threshold = GetEnvDoubleOrDefault(
        "SIMDIAG_RUCKIG_GLOBAL_LOOKAHEAD_MOTION_THRESHOLD", 8e-4, 1e-6, 0.05);
    const double accel_margin = GetEnvDoubleOrDefault(
        "SIMDIAG_RUCKIG_GLOBAL_LOOKAHEAD_ACCEL_MARGIN", 0.92, 0.10, 1.00);
    const double floor_ratio = GetEnvDoubleOrDefault(
        "SIMDIAG_RUCKIG_GLOBAL_LOOKAHEAD_FLOOR_RATIO", 0.10, 0.10, 0.98);
    const double cap_ratio = GetEnvDoubleOrDefault(
        "SIMDIAG_RUCKIG_GLOBAL_LOOKAHEAD_CAP_RATIO", 0.30, 0.20, 1.50);
    const double safety = std::max(1.0, safety_scale);
    const std::size_t n = knots.size();
    const int dof = knots.front().size();
    for (int j = 0; j < dof; ++j) {
        std::vector<double> seg_vel(n - 1, 0.0);
        for (std::size_t k = 0; k + 1 < n; ++k) {
            const double dt = std::max(1e-6, segment_durations[k]);
            const double delta = knots[k + 1].v[j] - knots[k].v[j];
            seg_vel[k] = delta / dt;
            if (std::abs(delta) < motion_threshold) {
                seg_vel[k] = 0.0;
            }
        }
        std::vector<double> v(n, 0.0);
        for (std::size_t i = 1; i + 1 < n; ++i) {
            const double s_prev = seg_vel[i - 1];
            const double s_next = seg_vel[i];
            if (s_prev * s_next <= 0.0) {
                v[i] = 0.0;
                continue;
            }
            const double sign = (s_prev >= 0.0) ? 1.0 : -1.0;
            const double expected = std::min(std::abs(s_prev), std::abs(s_next));
            double shaped = expected;
            const double existing = (*knot_velocities)[i][j];
            if (std::abs(existing) > 1e-10 &&
                ((existing >= 0.0) ? 1.0 : -1.0) == sign) {
                shaped = std::max(shaped, std::abs(existing));
            }
            v[i] = sign * shaped;
        }
        const double amax =
            (j < limits.a_max.size() && limits.a_max[j] > 1e-9 && std::isfinite(limits.a_max[j]))
                ? (accel_margin * limits.a_max[j] / safety)
                : std::numeric_limits<double>::infinity();
        if (std::isfinite(amax) && amax > 1e-9) {
            for (std::size_t i = 1; i < n; ++i) {
                const double dt = std::max(1e-6, segment_durations[i - 1]);
                const double dv = amax * dt;
                v[i] = ClampScalar(v[i], v[i - 1] - dv, v[i - 1] + dv);
            }
            for (std::size_t i = n - 1; i > 0; --i) {
                const double dt = std::max(1e-6, segment_durations[i - 1]);
                const double dv = amax * dt;
                v[i - 1] = ClampScalar(v[i - 1], v[i] - dv, v[i] + dv);
            }
        }
        const double vmax =
            (j < limits.v_max.size() && limits.v_max[j] > 1e-9 && std::isfinite(limits.v_max[j]))
                ? (0.95 * limits.v_max[j] / safety)
                : std::numeric_limits<double>::infinity();
        for (std::size_t i = 1; i + 1 < n; ++i) {
            const double s_prev = seg_vel[i - 1];
            const double s_next = seg_vel[i];
            if (s_prev * s_next <= 0.0) {
                v[i] = 0.0;
                continue;
            }
            const double sign = (s_prev >= 0.0) ? 1.0 : -1.0;
            const double expected = std::min(std::abs(s_prev), std::abs(s_next));
            if (!(expected > 1e-6)) {
                v[i] = 0.0;
                continue;
            }
            double floor_speed = floor_ratio * expected;
            double cap_speed = cap_ratio * expected;
            if (std::isfinite(vmax) && vmax > 1e-9) {
                cap_speed = std::min(cap_speed, vmax);
                floor_speed = std::min(floor_speed, cap_speed);
            }
            const double abs_v = std::abs(v[i]);
            const double shaped = ClampScalar(abs_v, floor_speed, std::max(floor_speed, cap_speed));
            v[i] = sign * shaped;
        }
        v.front() = 0.0;
        v.back() = 0.0;
        for (std::size_t i = 0; i < n; ++i) {
            (*knot_velocities)[i][j] = v[i];
        }
    }
}

void ApplyPathConsistentKnotVelocityLookahead(const std::vector<QModel>& knots,
                                              const std::vector<double>& segment_durations,
                                              const JointLimits& limits,
                                              double safety_scale,
                                              std::vector<Eigen::VectorXd>* knot_velocities) {
    if (knot_velocities == nullptr || knots.size() < 3 || knot_velocities->size() != knots.size() ||
        segment_durations.size() + 1 != knots.size()) {
        return;
    }
    if (!GetEnvBoolOrDefault("SIMDIAG_RUCKIG_PATH_LOOKAHEAD_ENABLE", false)) {
        return;
    }

    const int dof = knots.front().size();
    if (dof <= 0) {
        return;
    }
    const std::size_t n = knots.size();
    const std::size_t n_seg = n - 1;
    const double safety = std::max(1.0, safety_scale);
    const double motion_threshold = GetEnvDoubleOrDefault(
        "SIMDIAG_RUCKIG_PATH_LOOKAHEAD_MOTION_THRESHOLD", 1e-4, 1e-8, 1e-1);
    const double direction_dot_min = GetEnvDoubleOrDefault(
        "SIMDIAG_RUCKIG_PATH_LOOKAHEAD_DIRECTION_DOT_MIN", 0.15, -1.0, 1.0);
    const double accel_margin = GetEnvDoubleOrDefault(
        "SIMDIAG_RUCKIG_PATH_LOOKAHEAD_ACCEL_MARGIN", 0.90, 0.10, 1.00);
    const double speed_floor_ratio = GetEnvDoubleOrDefault(
        "SIMDIAG_RUCKIG_PATH_LOOKAHEAD_SPEED_FLOOR_RATIO", 0.0, 0.0, 0.98);
    const double speed_cap_ratio = GetEnvDoubleOrDefault(
        "SIMDIAG_RUCKIG_PATH_LOOKAHEAD_SPEED_CAP_RATIO", 1.0, 0.10, 1.20);
    const double blend = GetEnvDoubleOrDefault(
        "SIMDIAG_RUCKIG_PATH_LOOKAHEAD_BLEND", 0.0, 0.0, 1.0);

    std::vector<double> vmax_eff(static_cast<std::size_t>(dof), 1.0);
    std::vector<double> amax_eff(static_cast<std::size_t>(dof), std::numeric_limits<double>::infinity());
    for (int j = 0; j < dof; ++j) {
        if (j < limits.v_max.size() && limits.v_max[j] > 1e-9 && std::isfinite(limits.v_max[j])) {
            vmax_eff[static_cast<std::size_t>(j)] = limits.v_max[j] / safety;
        }
        if (j < limits.a_max.size() && limits.a_max[j] > 1e-9 && std::isfinite(limits.a_max[j])) {
            amax_eff[static_cast<std::size_t>(j)] = accel_margin * limits.a_max[j] / safety;
        }
    }

    struct SegmentInfo {
        bool valid{false};
        Eigen::VectorXd dir_norm;
        double speed{0.0};
    };
    std::vector<SegmentInfo> seg(n_seg, SegmentInfo{false, Eigen::VectorXd::Zero(dof), 0.0});
    for (std::size_t k = 0; k < n_seg; ++k) {
        const Eigen::VectorXd dq = knots[k + 1].v - knots[k].v;
        Eigen::VectorXd norm_vec = Eigen::VectorXd::Zero(dof);
        for (int j = 0; j < dof; ++j) {
            const double vj = std::max(1e-9, vmax_eff[static_cast<std::size_t>(j)]);
            norm_vec[j] = dq[j] / vj;
        }
        const double len = norm_vec.norm();
        if (!(std::isfinite(len) && len > motion_threshold)) {
            continue;
        }
        const double dt = std::max(1e-6, segment_durations[k]);
        seg[k].valid = true;
        seg[k].dir_norm = norm_vec / len;
        seg[k].speed = len / dt;
    }

    std::vector<Eigen::VectorXd> knot_dir(n, Eigen::VectorXd::Zero(dof));
    std::vector<bool> knot_valid(n, false);
    for (std::size_t i = 1; i + 1 < n; ++i) {
        const bool has_prev = seg[i - 1].valid;
        const bool has_next = seg[i].valid;
        if (!has_prev && !has_next) {
            continue;
        }
        if (has_prev && has_next) {
            const double d = seg[i - 1].dir_norm.dot(seg[i].dir_norm);
            if (d >= direction_dot_min) {
                const Eigen::VectorXd dir_sum = seg[i - 1].dir_norm + seg[i].dir_norm;
                const double dir_norm = dir_sum.norm();
                if (dir_norm > 1e-9) {
                    knot_dir[i] = dir_sum / dir_norm;
                    knot_valid[i] = true;
                    continue;
                }
            }
        }
        knot_dir[i] = has_next ? seg[i].dir_norm : seg[i - 1].dir_norm;
        knot_valid[i] = knot_dir[i].norm() > 1e-9;
    }

    std::vector<double> u_expected(n, 0.0);
    std::vector<double> u_cap(n, std::numeric_limits<double>::infinity());
    std::vector<double> u_acc_cap(n, std::numeric_limits<double>::infinity());
    std::vector<double> nonzero_expected;
    nonzero_expected.reserve(n);
    for (std::size_t i = 1; i + 1 < n; ++i) {
        if (!knot_valid[i] || !seg[i - 1].valid || !seg[i].valid) {
            continue;
        }
        const double dir_dot = seg[i - 1].dir_norm.dot(seg[i].dir_norm);
        if (dir_dot < direction_dot_min) {
            continue;
        }
        const double u = std::min(seg[i - 1].speed, seg[i].speed);
        if (!(std::isfinite(u) && u > 1e-8)) {
            continue;
        }
        u_expected[i] = u;
        nonzero_expected.push_back(u);

        double cap_speed = std::numeric_limits<double>::infinity();
        double cap_acc = std::numeric_limits<double>::infinity();
        for (int j = 0; j < dof; ++j) {
            const double dir_abs = std::abs(knot_dir[i][j]);
            if (dir_abs <= 1e-8) {
                continue;
            }
            cap_speed = std::min(cap_speed, speed_cap_ratio / dir_abs);
            const double vmax_j = std::max(1e-9, vmax_eff[static_cast<std::size_t>(j)]);
            const double amax_j = amax_eff[static_cast<std::size_t>(j)];
            if (std::isfinite(amax_j) && amax_j > 1e-9) {
                cap_acc = std::min(cap_acc, amax_j / (dir_abs * vmax_j));
            }
        }
        u_cap[i] = cap_speed;
        u_acc_cap[i] = cap_acc;
        if (std::isfinite(cap_speed) && cap_speed > 1e-8) {
            u_expected[i] = std::min(u_expected[i], cap_speed);
        }
    }

    if (nonzero_expected.size() >= 4) {
        const double cruise_ref = ComputeQuantile(nonzero_expected, 0.70);
        const double floor_speed = speed_floor_ratio * std::max(1e-8, cruise_ref);
        for (std::size_t i = 2; i + 2 < n; ++i) {
            if (u_expected[i] <= 1e-8) {
                continue;
            }
            u_expected[i] = std::max(u_expected[i], floor_speed);
            if (std::isfinite(u_cap[i]) && u_cap[i] > 1e-8) {
                u_expected[i] = std::min(u_expected[i], u_cap[i]);
            }
        }
    }

    std::vector<double> u_fwd = u_expected;
    u_fwd.front() = 0.0;
    u_fwd.back() = 0.0;
    for (std::size_t i = 1; i < n; ++i) {
        const double dt = std::max(1e-6, segment_durations[i - 1]);
        const double cap = std::isfinite(u_acc_cap[i]) ? u_acc_cap[i] : std::numeric_limits<double>::infinity();
        if (std::isfinite(cap) && cap > 1e-9) {
            const double du = cap * dt;
            u_fwd[i] = std::min(u_fwd[i], u_fwd[i - 1] + du);
        }
    }
    std::vector<double> u_bwd = u_fwd;
    for (std::size_t i = n - 1; i > 0; --i) {
        const double dt = std::max(1e-6, segment_durations[i - 1]);
        const double cap = std::isfinite(u_acc_cap[i - 1]) ? u_acc_cap[i - 1]
                                                           : std::numeric_limits<double>::infinity();
        if (std::isfinite(cap) && cap > 1e-9) {
            const double du = cap * dt;
            u_bwd[i - 1] = std::min(u_bwd[i - 1], u_bwd[i] + du);
        }
    }

    for (std::size_t i = 1; i + 1 < n; ++i) {
        if (!knot_valid[i] || !(u_expected[i] > 1e-8)) {
            (*knot_velocities)[i].setZero();
            continue;
        }
        const double u = std::max(0.0, std::min(u_expected[i], std::min(u_fwd[i], u_bwd[i])));
        if (!(u > 1e-8) || !std::isfinite(u)) {
            (*knot_velocities)[i].setZero();
            continue;
        }
        for (int j = 0; j < dof; ++j) {
            const double new_v = u * knot_dir[i][j] * vmax_eff[static_cast<std::size_t>(j)];
            const double old_v = (*knot_velocities)[i][j];
            double merged_v = new_v;
            if (std::abs(old_v) > 1e-10) {
                if (old_v * new_v > 0.0) {
                    merged_v = blend * new_v + (1.0 - blend) * old_v;
                }
            }
            const double vmax = (j < limits.v_max.size() && limits.v_max[j] > 1e-9 &&
                                 std::isfinite(limits.v_max[j]))
                                    ? (speed_cap_ratio * limits.v_max[j] / safety)
                                    : std::numeric_limits<double>::infinity();
            if (std::isfinite(vmax) && vmax > 1e-9) {
                merged_v = ClampScalar(merged_v, -vmax, vmax);
            }
            const double prev_delta = knots[i].v[j] - knots[i - 1].v[j];
            const double next_delta = knots[i + 1].v[j] - knots[i].v[j];
            if (prev_delta * next_delta <= 0.0 ||
                std::abs(prev_delta) < motion_threshold ||
                std::abs(next_delta) < motion_threshold) {
                merged_v = 0.0;
            }
            (*knot_velocities)[i][j] = merged_v;
        }
    }
    (*knot_velocities).front().setZero();
    (*knot_velocities).back().setZero();
}

double ComputeInteriorStopPenalty(const std::vector<QModel>& knots,
                                  const std::vector<Eigen::VectorXd>& knot_velocities,
                                  const std::vector<double>& segment_durations) {
    if (knots.size() < 3 || knot_velocities.size() != knots.size() ||
        segment_durations.size() + 1 != knots.size()) {
        return 0.0;
    }

    const double kMotionThreshold = GetEnvDoubleOrDefault(
        "SIMDIAG_RUCKIG_STOP_MOTION_THRESHOLD", 8e-4, 1e-5, 0.05);
    const double kVelocityFloorRatio = GetEnvDoubleOrDefault(
        "SIMDIAG_RUCKIG_STOP_FLOOR_RATIO", 0.58, 0.10, 0.95);
    constexpr std::size_t kBridgeLookaround = 3;
    double penalty = 0.0;
    for (std::size_t i = 1; i + 1 < knots.size(); ++i) {
        for (int j = 0; j < knots[i].v.size(); ++j) {
            double prev_delta = 0.0;
            double next_delta = 0.0;
            double prev_T = 0.0;
            double next_T = 0.0;
            for (std::size_t span = 1; span <= kBridgeLookaround && i >= span; ++span) {
                const double delta = knots[i].v[j] - knots[i - span].v[j];
                if (std::abs(delta) < kMotionThreshold) {
                    continue;
                }
                prev_delta = delta / static_cast<double>(span);
                for (std::size_t k = i - span; k < i; ++k) {
                    prev_T += std::max(1e-6, segment_durations[k]);
                }
                prev_T /= static_cast<double>(span);
                break;
            }
            for (std::size_t span = 1; span <= kBridgeLookaround && i + span < knots.size(); ++span) {
                const double delta = knots[i + span].v[j] - knots[i].v[j];
                if (std::abs(delta) < kMotionThreshold) {
                    continue;
                }
                next_delta = delta / static_cast<double>(span);
                for (std::size_t k = i; k < i + span; ++k) {
                    next_T += std::max(1e-6, segment_durations[k]);
                }
                next_T /= static_cast<double>(span);
                break;
            }
            if (std::abs(prev_delta) < kMotionThreshold || std::abs(next_delta) < kMotionThreshold ||
                prev_delta * next_delta <= 0.0) {
                continue;
            }
            const double expected_speed =
                std::min(std::abs(prev_delta) / prev_T, std::abs(next_delta) / next_T);
            const double actual_speed = std::abs(knot_velocities[i][j]);
            const double floor_speed = kVelocityFloorRatio * expected_speed;
            if (actual_speed + 1e-9 < floor_speed) {
                const double deficit = (floor_speed - actual_speed) / std::max(1e-6, floor_speed);
                penalty += 3.5 * deficit * deficit;
            }
        }
    }
    return penalty;
}

double ComputeSpeedFloorPenalty(const std::vector<QModel>& knots,
                                const std::vector<Eigen::VectorXd>& knot_velocities,
                                const std::vector<double>& segment_durations) {
    if (knots.size() < 3 || knot_velocities.size() != knots.size() ||
        segment_durations.size() + 1 != knots.size()) {
        return 0.0;
    }

    const double motion_threshold = GetEnvDoubleOrDefault(
        "SIMDIAG_RUCKIG_STOP_MOTION_THRESHOLD", 8e-4, 1e-5, 0.05);
    const double speed_guard_threshold = GetEnvDoubleOrDefault(
        "SIMDIAG_RUCKIG_STOP_SPEED_THRESHOLD", 6e-3, 1e-5, 0.2);
    const double target_floor_ratio = GetEnvDoubleOrDefault(
        "SIMDIAG_RUCKIG_SPEED_FLOOR_TARGET_RATIO", 0.82, 0.20, 0.98);
    constexpr std::size_t kBridgeLookaround = 3;

    double penalty = 0.0;
    std::size_t samples = 0;
    for (std::size_t i = 1; i + 1 < knots.size(); ++i) {
        for (int j = 0; j < knots[i].v.size(); ++j) {
            double prev_delta = 0.0;
            double next_delta = 0.0;
            double prev_T = 0.0;
            double next_T = 0.0;
            for (std::size_t span = 1; span <= kBridgeLookaround && i >= span; ++span) {
                const double delta = knots[i].v[j] - knots[i - span].v[j];
                if (std::abs(delta) < motion_threshold) {
                    continue;
                }
                prev_delta = delta / static_cast<double>(span);
                for (std::size_t k = i - span; k < i; ++k) {
                    prev_T += std::max(1e-6, segment_durations[k]);
                }
                prev_T /= static_cast<double>(span);
                break;
            }
            for (std::size_t span = 1; span <= kBridgeLookaround && i + span < knots.size(); ++span) {
                const double delta = knots[i + span].v[j] - knots[i].v[j];
                if (std::abs(delta) < motion_threshold) {
                    continue;
                }
                next_delta = delta / static_cast<double>(span);
                for (std::size_t k = i; k < i + span; ++k) {
                    next_T += std::max(1e-6, segment_durations[k]);
                }
                next_T /= static_cast<double>(span);
                break;
            }
            if (std::abs(prev_delta) < motion_threshold || std::abs(next_delta) < motion_threshold ||
                prev_delta * next_delta <= 0.0) {
                continue;
            }

            const double expected_speed =
                std::min(std::abs(prev_delta) / std::max(1e-6, prev_T),
                         std::abs(next_delta) / std::max(1e-6, next_T));
            if (!(expected_speed > speed_guard_threshold)) {
                continue;
            }
            const double actual_speed = std::abs(knot_velocities[i][j]);
            const double ratio = actual_speed / std::max(1e-9, expected_speed);
            const double deficit = std::max(0.0, target_floor_ratio - ratio);
            penalty += deficit * deficit;
            ++samples;
        }
    }

    if (samples == 0) {
        return 0.0;
    }
    return penalty / static_cast<double>(samples);
}

double ComputeVelocityFlipPenalty(const std::vector<QModel>& knots,
                                  const std::vector<Eigen::VectorXd>& knot_velocities,
                                  const std::vector<double>& segment_durations) {
    if (knots.size() < 3 || knot_velocities.size() != knots.size() ||
        segment_durations.size() + 1 != knots.size()) {
        return 0.0;
    }

    double penalty = 0.0;
    for (std::size_t i = 1; i + 1 < knots.size(); ++i) {
        const double prev_T = std::max(1e-6, segment_durations[i - 1]);
        const double next_T = std::max(1e-6, segment_durations[i]);
        for (int j = 0; j < knots[i].v.size(); ++j) {
            const double prev_delta = knots[i].v[j] - knots[i - 1].v[j];
            const double next_delta = knots[i + 1].v[j] - knots[i].v[j];
            const double prev_speed = std::abs(prev_delta) / prev_T;
            const double next_speed = std::abs(next_delta) / next_T;
            const double knot_speed = std::abs(knot_velocities[i][j]);
            if (prev_speed <= 1e-4 || next_speed <= 1e-4) {
                continue;
            }

            const double prev_sign = (prev_delta > 0.0) ? 1.0 : -1.0;
            const double next_sign = (next_delta > 0.0) ? 1.0 : -1.0;
            const double knot_sign = (knot_velocities[i][j] > 1e-6) ? 1.0 :
                                     ((knot_velocities[i][j] < -1e-6) ? -1.0 : 0.0);
            if (prev_sign != next_sign) {
                const double scale = std::min(prev_speed, next_speed);
                if (knot_sign != 0.0 && knot_sign != prev_sign) {
                    penalty += 0.9 * knot_speed / std::max(1e-6, scale);
                }
                continue;
            }

            const double expected_speed = std::min(prev_speed, next_speed);
            if (knot_sign != 0.0 && knot_sign != prev_sign) {
                penalty += 1.25 * knot_speed / std::max(1e-6, expected_speed);
                continue;
            }
            const double low_speed_floor = 0.40 * expected_speed;
            if (knot_speed + 1e-9 < low_speed_floor) {
                penalty += 1.20 * (low_speed_floor - knot_speed) / std::max(1e-6, low_speed_floor);
            }
        }
    }
    return penalty;
}

double ComputeDurationRoughnessPenalty(const std::vector<double>& segment_durations) {
    if (segment_durations.size() < 3) {
        return 0.0;
    }
    double penalty = 0.0;
    for (std::size_t i = 1; i + 1 < segment_durations.size(); ++i) {
        const double prev = std::max(1e-9, segment_durations[i - 1]);
        const double curr = std::max(1e-9, segment_durations[i]);
        const double next = std::max(1e-9, segment_durations[i + 1]);
        const double expected = 0.5 * (prev + next);
        const double rel = (curr - expected) / std::max(1e-9, expected);
        penalty += rel * rel;
    }
    return penalty / static_cast<double>(segment_durations.size() - 2);
}

bool HasInteriorStopViolation(const std::vector<QModel>& knots,
                              const std::vector<Eigen::VectorXd>& knot_velocities,
                              const std::vector<double>& segment_durations,
                              double velocity_floor_ratio) {
    if (knots.size() < 3 || knot_velocities.size() != knots.size() ||
        segment_durations.size() + 1 != knots.size()) {
        return false;
    }

    const double kMotionThreshold = GetEnvDoubleOrDefault(
        "SIMDIAG_RUCKIG_STOP_MOTION_THRESHOLD", 8e-4, 1e-5, 0.05);
    const double speed_guard_threshold = GetEnvDoubleOrDefault(
        "SIMDIAG_RUCKIG_STOP_SPEED_THRESHOLD", 6e-3, 1e-5, 0.2);
    const double severe_stop_ratio = GetEnvDoubleOrDefault(
        "SIMDIAG_RUCKIG_SEVERE_STOP_RATIO", 0.10, 0.01, 0.8);
    constexpr std::size_t kBridgeLookaround = 3;
    for (std::size_t i = 1; i + 1 < knots.size(); ++i) {
        for (int j = 0; j < knots[i].v.size(); ++j) {
            double prev_delta = 0.0;
            double next_delta = 0.0;
            double prev_T = 0.0;
            double next_T = 0.0;
            for (std::size_t span = 1; span <= kBridgeLookaround && i >= span; ++span) {
                const double delta = knots[i].v[j] - knots[i - span].v[j];
                if (std::abs(delta) < kMotionThreshold) {
                    continue;
                }
                prev_delta = delta / static_cast<double>(span);
                for (std::size_t k = i - span; k < i; ++k) {
                    prev_T += std::max(1e-6, segment_durations[k]);
                }
                prev_T /= static_cast<double>(span);
                break;
            }
            for (std::size_t span = 1; span <= kBridgeLookaround && i + span < knots.size(); ++span) {
                const double delta = knots[i + span].v[j] - knots[i].v[j];
                if (std::abs(delta) < kMotionThreshold) {
                    continue;
                }
                next_delta = delta / static_cast<double>(span);
                for (std::size_t k = i; k < i + span; ++k) {
                    next_T += std::max(1e-6, segment_durations[k]);
                }
                next_T /= static_cast<double>(span);
                break;
            }
            if (std::abs(prev_delta) < kMotionThreshold || std::abs(next_delta) < kMotionThreshold ||
                prev_delta * next_delta <= 0.0) {
                continue;
            }

            const double expected_speed =
                std::min(std::abs(prev_delta) / prev_T, std::abs(next_delta) / next_T);
            if (!(expected_speed > speed_guard_threshold)) {
                continue;
            }
            const double actual_speed = std::abs(knot_velocities[i][j]);
            const double floor_speed = velocity_floor_ratio * expected_speed;
            const bool severe_stop = actual_speed < severe_stop_ratio * expected_speed;
            if (severe_stop && actual_speed + 1e-9 < floor_speed) {
                return true;
            }
        }
    }
    return false;
}

void ApplyTerminalEntryVelocityLimit(const Eigen::VectorXd& q0,
                                     const Eigen::VectorXd& q1,
                                     double segment_T,
                                     Eigen::VectorXd* v0) {
    if (v0 == nullptr || !(segment_T > 1e-9)) {
        return;
    }
    constexpr double kResidualMotionThreshold = 2e-3;
    constexpr double kTerminalEntryFactor = 0.82;
    for (int j = 0; j < q0.size(); ++j) {
        const double delta = q1[j] - q0[j];
        const double abs_delta = std::abs(delta);
        if (abs_delta < kResidualMotionThreshold) {
            continue;
        }
        const double preferred_sign = (delta >= 0.0) ? 1.0 : -1.0;
        const double v = (*v0)[j];
        if (std::abs(v) <= 1e-8) {
            continue;
        }
        const double v_sign = (v >= 0.0) ? 1.0 : -1.0;
        if (v_sign != preferred_sign) {
            continue;
        }
        const double max_entry_speed = kTerminalEntryFactor * abs_delta / segment_T;
        if (std::abs(v) > max_entry_speed) {
            (*v0)[j] = preferred_sign * max_entry_speed;
        }
    }
}

void ApplyTerminalCriticalJointMonotonicClamp(const Eigen::VectorXd& q0,
                                              const Eigen::VectorXd& q1,
                                              double segment_T,
                                              Eigen::VectorXd* v0,
                                              Eigen::VectorXd* v1) {
    if (v0 == nullptr || v1 == nullptr || !(segment_T > 1e-9)) {
        return;
    }
    constexpr double kResidualMotionThreshold = 2e-3;
    constexpr double kResidualStopThreshold = 3e-2;
    constexpr double kTerminalSpeedFactor = 0.55;
    const int dof = q0.size();
    const int j_begin = std::max(0, dof - 3);
    for (int j = j_begin; j < dof; ++j) {
        const double delta = q1[j] - q0[j];
        const double abs_delta = std::abs(delta);
        if (abs_delta < kResidualMotionThreshold) {
            (*v0)[j] = 0.0;
            (*v1)[j] = 0.0;
            continue;
        }
        if (abs_delta < kResidualStopThreshold) {
            (*v0)[j] = 0.0;
            (*v1)[j] = 0.0;
            continue;
        }
        const double preferred_sign = (delta >= 0.0) ? 1.0 : -1.0;
        const double max_speed = kTerminalSpeedFactor * abs_delta / segment_T;
        auto clamp_signed = [&](double value) {
            if (std::abs(value) <= 1e-8) return 0.0;
            const double sign = (value >= 0.0) ? 1.0 : -1.0;
            if (sign != preferred_sign) return 0.0;
            return preferred_sign * std::min(std::abs(value), max_speed);
        };
        (*v0)[j] = clamp_signed((*v0)[j]);
        (*v1)[j] = clamp_signed((*v1)[j]);
    }
}

void ClampSegmentBoundaryVelocityByDisplacement(const Eigen::VectorXd& q0,
                                                const Eigen::VectorXd& q1,
                                                double segment_T,
                                                bool allow_adjust_v0,
                                                Eigen::VectorXd* v0,
                                                Eigen::VectorXd* v1) {
    if (v0 == nullptr || v1 == nullptr || !(segment_T > 1e-9)) {
        return;
    }
    constexpr double kTinyMotion = 1e-4;
    constexpr double kRatioLong = 1.15;
    constexpr double kRatioShort = 0.72;
    constexpr double kShortMotionScale = 0.02;
    for (int j = 0; j < q0.size(); ++j) {
        const double delta = q1[j] - q0[j];
        const double abs_delta = std::abs(delta);
        if (abs_delta < kTinyMotion) {
            if (allow_adjust_v0) {
                (*v0)[j] = 0.0;
            }
            (*v1)[j] = 0.0;
            continue;
        }
        const double preferred_sign = (delta >= 0.0) ? 1.0 : -1.0;
        const double alpha = ClampScalar(abs_delta / kShortMotionScale, 0.0, 1.0);
        const double ratio = (1.0 - alpha) * kRatioShort + alpha * kRatioLong;
        const double max_speed = ratio * abs_delta / segment_T;
        auto clamp_signed = [&](double value, bool allow_update) {
            if (!allow_update) {
                return value;
            }
            if (std::abs(value) <= 1e-9) {
                return 0.0;
            }
            const double sign = (value >= 0.0) ? 1.0 : -1.0;
            if (sign != preferred_sign) {
                return 0.0;
            }
            return preferred_sign * std::min(std::abs(value), max_speed);
        };
        (*v0)[j] = clamp_signed((*v0)[j], allow_adjust_v0);
        (*v1)[j] = clamp_signed((*v1)[j], true);
    }
}

struct SepticMonotonicStats {
    double worst_violation{0.0};
    int zero_crossings{0};
    Eigen::VectorXd worst_violation_per_joint;
    Eigen::VectorXi zero_crossings_per_joint;
};

bool IsSmallTerminalResidualCloseout(const std::vector<QModel>& knots,
                                     std::size_t last_segment_end_idx) {
    if (knots.size() < 3 || last_segment_end_idx + 1 != knots.size() || last_segment_end_idx < 2) {
        return false;
    }
    const Eigen::VectorXd prev_delta = knots[last_segment_end_idx - 1].v - knots[last_segment_end_idx - 2].v;
    const Eigen::VectorXd last_delta = knots[last_segment_end_idx].v - knots[last_segment_end_idx - 1].v;
    const double prev_norm = prev_delta.norm();
    const double last_norm = last_delta.norm();
    if (!(prev_norm > 1e-6) || !(last_norm > 1e-6)) {
        return false;
    }
    return last_norm <= 0.18 * prev_norm && last_norm <= 0.06;
}

SepticMonotonicStats EvaluateSepticMonotonicStats(const SepticCoeffMatrix& coeffs,
                                                  double duration_s,
                                                  const Eigen::VectorXd& q0,
                                                  const Eigen::VectorXd& q1) {
    SepticMonotonicStats stats;
    stats.worst_violation_per_joint = Eigen::VectorXd::Zero(q0.size());
    stats.zero_crossings_per_joint = Eigen::VectorXi::Zero(q0.size());
    std::vector<int> prev_sign(static_cast<std::size_t>(q0.size()), 0);
    const int monotonic_samples = std::max(256, 4 * kRuckigSamplesPerSegment);
    for (int sample = 0; sample <= monotonic_samples; ++sample) {
        const double alpha = static_cast<double>(sample) / static_cast<double>(monotonic_samples);
        Eigen::VectorXd sq, sdq, sddq, sjerk;
        EvaluateSepticCoefficientsAt(coeffs, duration_s, duration_s * alpha, &sq, &sdq, &sddq, &sjerk);
        for (int j = 0; j < q0.size(); ++j) {
            const double net = q1[j] - q0[j];
            if (std::abs(net) <= 1e-8) {
                continue;
            }
            const int sign = (sdq[j] > 1e-10) ? 1 : ((sdq[j] < -1e-10) ? -1 : 0);
            const int net_sign = (net > 0.0) ? 1 : -1;
            if (sign != 0 && sign != net_sign) {
                stats.worst_violation = std::max(stats.worst_violation, std::abs(sdq[j]));
                stats.worst_violation_per_joint[j] =
                    std::max(stats.worst_violation_per_joint[j], std::abs(sdq[j]));
            }
            if (sign != 0 && prev_sign[static_cast<std::size_t>(j)] != 0 && sign != prev_sign[static_cast<std::size_t>(j)]) {
                stats.zero_crossings++;
                stats.zero_crossings_per_joint[j]++;
            }
            if (sign != 0) {
                prev_sign[static_cast<std::size_t>(j)] = sign;
            }
        }
    }
    return stats;
}

double ComputeNormalizedDurationMismatch(const std::vector<double>& reference_durations,
                                         const std::vector<double>& seed_durations) {
    if (reference_durations.size() != seed_durations.size() || reference_durations.empty()) {
        return 0.0;
    }
    const double ref_total =
        std::accumulate(reference_durations.begin(), reference_durations.end(), 0.0);
    const double seed_total =
        std::accumulate(seed_durations.begin(), seed_durations.end(), 0.0);
    if (!(ref_total > 0.0) || !(seed_total > 0.0)) {
        return 0.0;
    }

    double mismatch = 0.0;
    for (std::size_t i = 0; i < reference_durations.size(); ++i) {
        mismatch += std::abs(reference_durations[i] / ref_total - seed_durations[i] / seed_total);
    }
    return 0.5 * mismatch;
}

std::vector<double> ProjectPreferredSegmentDurations(const std::vector<double>& preferred_durations,
                                                     const std::vector<double>& lower_bounds,
                                                     double target_total) {
    if (preferred_durations.size() != lower_bounds.size() || preferred_durations.empty()) {
        return lower_bounds;
    }

    std::vector<double> projected = lower_bounds;
    const double lower_total = std::accumulate(lower_bounds.begin(), lower_bounds.end(), 0.0);
    if (!(target_total > lower_total + 1e-12)) {
        return projected;
    }

    std::vector<bool> fixed(preferred_durations.size(), false);
    double fixed_total = 0.0;
    while (true) {
        double free_weight = 0.0;
        for (std::size_t i = 0; i < preferred_durations.size(); ++i) {
            if (!fixed[i]) {
                free_weight += std::max(1e-12, preferred_durations[i]);
            }
        }
        if (!(free_weight > 0.0)) {
            break;
        }

        const double free_total = target_total - fixed_total;
        bool changed = false;
        for (std::size_t i = 0; i < preferred_durations.size(); ++i) {
            if (fixed[i]) {
                continue;
            }
            const double desired = free_total * std::max(1e-12, preferred_durations[i]) / free_weight;
            if (desired + 1e-12 < lower_bounds[i]) {
                fixed[i] = true;
                projected[i] = lower_bounds[i];
                fixed_total += projected[i];
                changed = true;
            }
        }
        if (!changed) {
            break;
        }
    }

    double free_weight = 0.0;
    for (std::size_t i = 0; i < preferred_durations.size(); ++i) {
        if (!fixed[i]) {
            free_weight += std::max(1e-12, preferred_durations[i]);
        }
    }
    if (!(free_weight > 0.0)) {
        return projected;
    }

    const double free_total = target_total - fixed_total;
    for (std::size_t i = 0; i < preferred_durations.size(); ++i) {
        if (fixed[i]) {
            continue;
        }
        projected[i] = free_total * std::max(1e-12, preferred_durations[i]) / free_weight;
    }
    return projected;
}

struct UnifiedSmoothingConfig {
    bool enable{false};
    bool force_septic_backend{false};
    int velocity_iterations{3};
    int accel_iterations{2};
    int jerk_iterations{1};
    double velocity_data_weight{1.0};
    double velocity_smooth_weight{0.35};
    double accel_data_weight{1.0};
    double accel_smooth_weight{0.25};
    double jerk_data_weight{1.0};
    double jerk_smooth_weight{0.20};
    double tiny_motion_threshold{2e-5};
    double monotonic_floor_ratio{0.48};
    double monotonic_cap_ratio{1.18};
    double monotonic_floor_activation_speed{0.0};
    int dynamic_projection_iterations{8};
    double projection_margin{1.02};
    double dynamic_ratio_tolerance{1e-3};
};

UnifiedSmoothingConfig LoadUnifiedSmoothingConfig() {
    UnifiedSmoothingConfig cfg;
    // Keep unified smoothing as an explicit diagnostic opt-in to avoid
    // hidden second-pass reshaping on top of the planned time-law.
    cfg.enable = GetEnvBoolOrDefault("SIMDIAG_UNIFIED_SMOOTH_ENABLE", false);
    cfg.force_septic_backend =
        GetEnvBoolOrDefault("SIMDIAG_UNIFIED_SMOOTH_FORCE_SEPTIC", false);
    cfg.velocity_iterations = static_cast<int>(GetEnvDoubleOrDefault(
        "SIMDIAG_UNIFIED_SMOOTH_VEL_ITERS", 3.0, 1.0, 16.0));
    cfg.accel_iterations = static_cast<int>(GetEnvDoubleOrDefault(
        "SIMDIAG_UNIFIED_SMOOTH_ACC_ITERS", 2.0, 1.0, 16.0));
    cfg.jerk_iterations = static_cast<int>(GetEnvDoubleOrDefault(
        "SIMDIAG_UNIFIED_SMOOTH_JERK_ITERS", 1.0, 1.0, 16.0));
    cfg.velocity_data_weight = GetEnvDoubleOrDefault(
        "SIMDIAG_UNIFIED_SMOOTH_VEL_DATA_W", 1.0, 1e-4, 100.0);
    cfg.velocity_smooth_weight = GetEnvDoubleOrDefault(
        "SIMDIAG_UNIFIED_SMOOTH_VEL_SMOOTH_W", 0.35, 1e-4, 100.0);
    cfg.accel_data_weight = GetEnvDoubleOrDefault(
        "SIMDIAG_UNIFIED_SMOOTH_ACC_DATA_W", 1.0, 1e-4, 100.0);
    cfg.accel_smooth_weight = GetEnvDoubleOrDefault(
        "SIMDIAG_UNIFIED_SMOOTH_ACC_SMOOTH_W", 0.25, 1e-4, 100.0);
    cfg.jerk_data_weight = GetEnvDoubleOrDefault(
        "SIMDIAG_UNIFIED_SMOOTH_JERK_DATA_W", 1.0, 1e-4, 100.0);
    cfg.jerk_smooth_weight = GetEnvDoubleOrDefault(
        "SIMDIAG_UNIFIED_SMOOTH_JERK_SMOOTH_W", 0.20, 1e-4, 100.0);
    cfg.tiny_motion_threshold = GetEnvDoubleOrDefault(
        "SIMDIAG_UNIFIED_SMOOTH_TINY_MOTION", 2e-5, 1e-8, 1e-2);
    cfg.monotonic_floor_ratio = GetEnvDoubleOrDefault(
        "SIMDIAG_UNIFIED_SMOOTH_MONO_FLOOR", 0.48, 0.0, 0.99);
    cfg.monotonic_cap_ratio = GetEnvDoubleOrDefault(
        "SIMDIAG_UNIFIED_SMOOTH_MONO_CAP", 1.18, 0.1, 3.0);
    cfg.monotonic_floor_activation_speed = GetEnvDoubleOrDefault(
        "SIMDIAG_UNIFIED_SMOOTH_MONO_FLOOR_ACTIVATION_SPEED", 0.0, 0.0, 5.0);
    cfg.dynamic_projection_iterations = static_cast<int>(GetEnvDoubleOrDefault(
        "SIMDIAG_UNIFIED_SMOOTH_PROJ_ITERS", 8.0, 1.0, 64.0));
    cfg.projection_margin = GetEnvDoubleOrDefault(
        "SIMDIAG_UNIFIED_SMOOTH_PROJ_MARGIN", 1.02, 1.0, 1.3);
    cfg.dynamic_ratio_tolerance = GetEnvDoubleOrDefault(
        "SIMDIAG_UNIFIED_SMOOTH_RATIO_TOL", 1e-3, 1e-6, 0.1);
    return cfg;
}

std::vector<double> BuildSegmentDurationsFromPoints(
    const std::vector<TimedJointTrajectoryPoint>& points) {
    std::vector<double> dt;
    if (points.size() < 2) {
        return dt;
    }
    dt.reserve(points.size() - 1);
    for (std::size_t i = 1; i < points.size(); ++i) {
        const double seg_dt =
            std::max(1e-6, points[i].time_from_start_s - points[i - 1].time_from_start_s);
        dt.push_back(seg_dt);
    }
    return dt;
}

bool SolveTridiagonalLinearSystem(const std::vector<double>& lower,
                                  const std::vector<double>& diag,
                                  const std::vector<double>& upper,
                                  const std::vector<double>& rhs,
                                  std::vector<double>* out) {
    if (out == nullptr) {
        return false;
    }
    const std::size_t n = diag.size();
    if (n == 0 || lower.size() != n || upper.size() != n || rhs.size() != n) {
        return false;
    }
    std::vector<double> c_prime(n, 0.0);
    std::vector<double> d_prime(n, 0.0);
    const double d0 = diag[0];
    if (!(std::abs(d0) > 1e-12) || !std::isfinite(d0)) {
        return false;
    }
    c_prime[0] = upper[0] / d0;
    d_prime[0] = rhs[0] / d0;
    for (std::size_t i = 1; i < n; ++i) {
        const double denom = diag[i] - lower[i] * c_prime[i - 1];
        if (!(std::abs(denom) > 1e-12) || !std::isfinite(denom)) {
            return false;
        }
        c_prime[i] = (i + 1 < n) ? (upper[i] / denom) : 0.0;
        d_prime[i] = (rhs[i] - lower[i] * d_prime[i - 1]) / denom;
    }
    out->assign(n, 0.0);
    (*out)[n - 1] = d_prime[n - 1];
    for (std::size_t i = n - 1; i-- > 0;) {
        (*out)[i] = d_prime[i] - c_prime[i] * (*out)[i + 1];
    }
    return true;
}

void SmoothScalarSequenceL2(const std::vector<double>& reference,
                            const std::vector<double>& segment_dt,
                            double data_weight,
                            double smooth_weight,
                            int iterations,
                            double start_value,
                            double end_value,
                            std::vector<double>* values) {
    if (values == nullptr || reference.empty()) {
        return;
    }
    const std::size_t n = reference.size();
    if (n == 1) {
        values->assign(1, start_value);
        return;
    }
    if (segment_dt.size() + 1 != n) {
        *values = reference;
        (*values).front() = start_value;
        (*values).back() = end_value;
        return;
    }
    std::vector<double> working = reference;
    working.front() = start_value;
    working.back() = end_value;
    const int iters = std::max(1, iterations);
    for (int it = 0; it < iters; ++it) {
        std::vector<double> lower(n, 0.0);
        std::vector<double> diag(n, 0.0);
        std::vector<double> upper(n, 0.0);
        std::vector<double> rhs(n, 0.0);
        diag.front() = 1.0;
        rhs.front() = start_value;
        diag.back() = 1.0;
        rhs.back() = end_value;
        for (std::size_t i = 1; i + 1 < n; ++i) {
            const double dt_prev = std::max(1e-6, segment_dt[i - 1]);
            const double dt_next = std::max(1e-6, segment_dt[i]);
            const double w_prev = smooth_weight / dt_prev;
            const double w_next = smooth_weight / dt_next;
            lower[i] = -w_prev;
            diag[i] = data_weight + w_prev + w_next;
            upper[i] = -w_next;
            rhs[i] = data_weight * reference[i];
        }
        std::vector<double> solved;
        if (!SolveTridiagonalLinearSystem(lower, diag, upper, rhs, &solved)) {
            break;
        }
        working.swap(solved);
        working.front() = start_value;
        working.back() = end_value;
    }
    *values = std::move(working);
}

void EnforceVelocityDirectionAndWindow(const std::vector<double>& q,
                                       const std::vector<double>& segment_dt,
                                       double v_max,
                                       const UnifiedSmoothingConfig& cfg,
                                       std::vector<double>* velocity) {
    if (velocity == nullptr || velocity->size() != q.size() || q.size() < 3 ||
        segment_dt.size() + 1 != q.size()) {
        return;
    }
    (*velocity).front() = 0.0;
    (*velocity).back() = 0.0;
    for (std::size_t i = 1; i + 1 < q.size(); ++i) {
        const double prev_delta = q[i] - q[i - 1];
        const double next_delta = q[i + 1] - q[i];
        if (std::abs(prev_delta) < cfg.tiny_motion_threshold ||
            std::abs(next_delta) < cfg.tiny_motion_threshold ||
            prev_delta * next_delta <= 0.0) {
            (*velocity)[i] = 0.0;
            continue;
        }
        const double dt_prev = std::max(1e-6, segment_dt[i - 1]);
        const double dt_next = std::max(1e-6, segment_dt[i]);
        const double sign = (prev_delta >= 0.0) ? 1.0 : -1.0;
        const double expected =
            std::min(std::abs(prev_delta) / dt_prev, std::abs(next_delta) / dt_next);
        if (!(expected > 1e-8) || !std::isfinite(expected) ||
            expected < cfg.monotonic_floor_activation_speed) {
            (*velocity)[i] = 0.0;
            continue;
        }
        double cap = cfg.monotonic_cap_ratio * expected;
        if (v_max > 1e-9 && std::isfinite(v_max)) {
            cap = std::min(cap, 0.95 * v_max);
        }
        const double floor = std::min(cfg.monotonic_floor_ratio * expected, cap);
        double abs_v = std::abs((*velocity)[i]);
        const double current_sign = ((*velocity)[i] >= 0.0) ? 1.0 : -1.0;
        if (abs_v <= 1e-10 || current_sign != sign) {
            abs_v = floor;
        }
        abs_v = ClampScalar(abs_v, floor, std::max(floor, cap));
        (*velocity)[i] = sign * abs_v;
    }
}

std::vector<double> EstimateAccelerationFromVelocity(
    const std::vector<double>& velocity,
    const std::vector<double>& segment_dt) {
    std::vector<double> accel(velocity.size(), 0.0);
    if (velocity.size() < 3 || segment_dt.size() + 1 != velocity.size()) {
        return accel;
    }
    for (std::size_t i = 1; i + 1 < velocity.size(); ++i) {
        const double dt_prev = std::max(1e-6, segment_dt[i - 1]);
        const double dt_next = std::max(1e-6, segment_dt[i]);
        const double a_prev = (velocity[i] - velocity[i - 1]) / dt_prev;
        const double a_next = (velocity[i + 1] - velocity[i]) / dt_next;
        accel[i] = 0.5 * (a_prev + a_next);
    }
    return accel;
}

bool ComputeSepticDynamicRatios(const std::vector<TimedJointTrajectoryPoint>& points,
                                const JointLimits& limits,
                                double* max_v_ratio,
                                double* max_a_ratio,
                                double* max_j_ratio,
                                std::string* error) {
    if (max_v_ratio == nullptr || max_a_ratio == nullptr || max_j_ratio == nullptr) {
        if (error) {
            *error = "ComputeSepticDynamicRatios output pointer is null.";
        }
        return false;
    }
    *max_v_ratio = 0.0;
    *max_a_ratio = 0.0;
    *max_j_ratio = 0.0;
    if (points.size() < 2) {
        return true;
    }
    for (std::size_t i = 1; i < points.size(); ++i) {
        const auto& p0 = points[i - 1];
        const auto& p1 = points[i];
        const double segment_T =
            std::max(1e-6, p1.time_from_start_s - p0.time_from_start_s);
        SepticCoeffMatrix coeffs;
        std::string coeff_error;
        if (!BuildSepticCoefficients(p0.q_model.v,
                                     p1.q_model.v,
                                     p0.dq_model,
                                     p1.dq_model,
                                     p0.ddq_model,
                                     p1.ddq_model,
                                     segment_T,
                                     &coeffs,
                                     &coeff_error)) {
            if (error) {
                *error = coeff_error;
            }
            return false;
        }
        for (int sample = 0; sample <= kRuckigSamplesPerSegment; ++sample) {
            const double alpha =
                static_cast<double>(sample) / static_cast<double>(kRuckigSamplesPerSegment);
            Eigen::VectorXd q, dq, ddq, dddq;
            EvaluateSepticCoefficientsAt(
                coeffs, segment_T, segment_T * alpha, &q, &dq, &ddq, &dddq);
            for (int j = 0; j < dq.size(); ++j) {
                if (limits.v_max[j] > 1e-12 && std::isfinite(limits.v_max[j])) {
                    *max_v_ratio = std::max(*max_v_ratio, std::abs(dq[j]) / limits.v_max[j]);
                }
                if (limits.a_max[j] > 1e-12 && std::isfinite(limits.a_max[j])) {
                    *max_a_ratio = std::max(*max_a_ratio, std::abs(ddq[j]) / limits.a_max[j]);
                }
                if (limits.j_max[j] > 1e-12 && std::isfinite(limits.j_max[j])) {
                    *max_j_ratio = std::max(*max_j_ratio, std::abs(dddq[j]) / limits.j_max[j]);
                }
            }
        }
    }
    return true;
}

bool ApplyUnifiedSmoothingOptimization(const JointLimits& limits,
                                       TimeParameterizationResult* out,
                                       std::string* error) {
    if (out == nullptr) {
        if (error) {
            *error = "Unified smoothing output pointer is null.";
        }
        return false;
    }
    const UnifiedSmoothingConfig cfg = LoadUnifiedSmoothingConfig();
    if (!cfg.enable) {
        return true;
    }
    auto& points = out->trajectory.points;
    if (points.size() < 2) {
        return true;
    }
    const int dof = points.front().q_model.v.size();
    if (dof <= 0) {
        return true;
    }
    for (auto& pt : points) {
        if (pt.q_model.v.size() != dof || !pt.q_model.v.allFinite()) {
            if (error) {
                *error = "Unified smoothing: trajectory points contain invalid q_model.";
            }
            return false;
        }
        if (pt.dq_model.size() != dof || !pt.dq_model.allFinite()) {
            pt.dq_model = Eigen::VectorXd::Zero(dof);
        }
        if (pt.ddq_model.size() != dof || !pt.ddq_model.allFinite()) {
            pt.ddq_model = Eigen::VectorXd::Zero(dof);
        }
    }
    const std::vector<double> segment_dt = BuildSegmentDurationsFromPoints(points);
    if (segment_dt.size() + 1 != points.size()) {
        if (error) {
            *error = "Unified smoothing: failed to build valid segment durations.";
        }
        return false;
    }

    for (int j = 0; j < dof; ++j) {
        std::vector<double> qj(points.size(), 0.0);
        std::vector<double> v_ref(points.size(), 0.0);
        std::vector<double> a_ref(points.size(), 0.0);
        for (std::size_t i = 0; i < points.size(); ++i) {
            qj[i] = points[i].q_model.v[j];
            v_ref[i] = points[i].dq_model[j];
            a_ref[i] = points[i].ddq_model[j];
        }
        for (std::size_t i = 1; i + 1 < points.size(); ++i) {
            const double dt_prev = std::max(1e-6, segment_dt[i - 1]);
            const double dt_next = std::max(1e-6, segment_dt[i]);
            const double fd = 0.5 * ((qj[i] - qj[i - 1]) / dt_prev + (qj[i + 1] - qj[i]) / dt_next);
            if (!std::isfinite(v_ref[i])) {
                v_ref[i] = fd;
            } else {
                v_ref[i] = 0.60 * v_ref[i] + 0.40 * fd;
            }
        }
        v_ref.front() = 0.0;
        v_ref.back() = 0.0;

        std::vector<double> v_smooth = v_ref;
        SmoothScalarSequenceL2(v_ref,
                               segment_dt,
                               cfg.velocity_data_weight,
                               cfg.velocity_smooth_weight,
                               cfg.velocity_iterations,
                               0.0,
                               0.0,
                               &v_smooth);
        const double vmax =
            (j < limits.v_max.size() && limits.v_max[j] > 1e-9 && std::isfinite(limits.v_max[j]))
                ? limits.v_max[j]
                : std::numeric_limits<double>::infinity();
        EnforceVelocityDirectionAndWindow(qj, segment_dt, vmax, cfg, &v_smooth);
        SmoothScalarSequenceL2(v_smooth,
                               segment_dt,
                               cfg.velocity_data_weight,
                               0.35 * cfg.velocity_smooth_weight,
                               1,
                               0.0,
                               0.0,
                               &v_smooth);
        EnforceVelocityDirectionAndWindow(qj, segment_dt, vmax, cfg, &v_smooth);

        std::vector<double> a_seed = EstimateAccelerationFromVelocity(v_smooth, segment_dt);
        for (std::size_t i = 1; i + 1 < a_seed.size(); ++i) {
            if (std::isfinite(a_ref[i])) {
                a_seed[i] = 0.55 * a_seed[i] + 0.45 * a_ref[i];
            }
        }
        std::vector<double> a_smooth = a_seed;
        SmoothScalarSequenceL2(a_seed,
                               segment_dt,
                               cfg.accel_data_weight,
                               cfg.accel_smooth_weight,
                               cfg.accel_iterations,
                               0.0,
                               0.0,
                               &a_smooth);
        const double amax =
            (j < limits.a_max.size() && limits.a_max[j] > 1e-9 && std::isfinite(limits.a_max[j]))
                ? (0.92 * limits.a_max[j])
                : std::numeric_limits<double>::infinity();
        if (std::isfinite(amax)) {
            for (std::size_t i = 1; i + 1 < a_smooth.size(); ++i) {
                a_smooth[i] = ClampScalar(a_smooth[i], -amax, amax);
            }
        }
        SmoothScalarSequenceL2(a_smooth,
                               segment_dt,
                               cfg.jerk_data_weight,
                               cfg.jerk_smooth_weight,
                               cfg.jerk_iterations,
                               0.0,
                               0.0,
                               &a_smooth);
        a_smooth.front() = 0.0;
        a_smooth.back() = 0.0;

        for (std::size_t i = 0; i < points.size(); ++i) {
            points[i].dq_model[j] = v_smooth[i];
            points[i].ddq_model[j] = a_smooth[i];
        }
    }

    for (int iter = 0; iter < cfg.dynamic_projection_iterations; ++iter) {
        double ratio_v = 0.0;
        double ratio_a = 0.0;
        double ratio_j = 0.0;
        std::string ratio_error;
        if (!ComputeSepticDynamicRatios(points, limits, &ratio_v, &ratio_a, &ratio_j, &ratio_error)) {
            if (error) {
                *error = ratio_error;
            }
            return false;
        }
        const double worst_ratio = std::max({ratio_v, ratio_a, ratio_j});
        if (!(worst_ratio > 1.0 + cfg.dynamic_ratio_tolerance) || !std::isfinite(worst_ratio)) {
            break;
        }
        const double scale =
            ClampScalar(1.0 / (worst_ratio * cfg.projection_margin), 0.20, 0.98);
        for (std::size_t i = 1; i + 1 < points.size(); ++i) {
            points[i].dq_model *= scale;
            points[i].ddq_model *= scale;
        }
    }

    for (auto& pt : points) {
        if (!pt.dq_model.allFinite() || !pt.ddq_model.allFinite()) {
            if (error) {
                *error = "Unified smoothing produced non-finite dq/ddq.";
            }
            return false;
        }
    }
    points.front().dq_model.setZero();
    points.front().ddq_model.setZero();
    points.back().dq_model.setZero();
    points.back().ddq_model.setZero();

    double smoothed_v_ratio = 0.0;
    double smoothed_a_ratio = 0.0;
    double smoothed_j_ratio = 0.0;
    std::string ratio_error;
    if (!ComputeSepticDynamicRatios(
            points, limits, &smoothed_v_ratio, &smoothed_a_ratio, &smoothed_j_ratio, &ratio_error)) {
        if (error) {
            *error = ratio_error;
        }
        return false;
    }
    out->report.max_v_ratio = smoothed_v_ratio;
    out->report.max_a_ratio = smoothed_a_ratio;
    out->report.max_j_ratio = smoothed_j_ratio;

    if (cfg.force_septic_backend) {
        out->trajectory.backend = TimeParameterizationBackend::Septic;
        out->trajectory.ruckig_segments.clear();
    }
    out->debug_knot_q_model.clear();
    out->debug_knot_dq_model.clear();
    out->debug_knot_ddq_model.clear();
    out->debug_knot_q_model.reserve(points.size());
    out->debug_knot_dq_model.reserve(points.size());
    out->debug_knot_ddq_model.reserve(points.size());
    for (const auto& pt : points) {
        out->debug_knot_q_model.push_back(pt.q_model);
        out->debug_knot_dq_model.push_back(pt.dq_model);
        out->debug_knot_ddq_model.push_back(pt.ddq_model);
    }
    out->debug_segment_durations_s = segment_dt;
    if (out->report.reason == "ok") {
        out->report.reason = "ok|unified_smoothing";
    } else if (out->report.reason.find("unified_smoothing") == std::string::npos) {
        out->report.reason += "|unified_smoothing";
    }
    return true;
}

}  // namespace

TrajectoryTimeParameterizer::TrajectoryTimeParameterizer(const JointSpaceMapper& mapper)
    : mapper_(mapper) {}

bool TrajectoryTimeParameterizer::ValidateRequest(const JointSpaceMapper& mapper,
                                                  const TimeParameterizationRequest& request,
                                                  std::string* error) {
    if (!(request.cfg.min_segment_duration_s > 0.0) ||
        !(request.cfg.max_segment_duration_s >= request.cfg.min_segment_duration_s)) {
        if (error) {
            *error = "TimeParameterizerConfig segment duration bounds are invalid.";
        }
        return false;
    }
    if (!(request.cfg.segment_safety_scale >= 1.0)) {
        if (error) {
            *error = "TimeParameterizerConfig.segment_safety_scale must be >= 1.";
        }
        return false;
    }
    if (request.joint_path.q_knots.empty()) {
        if (error) {
            *error = "JointPath is empty.";
        }
        return false;
    }
    for (const QModel& q : request.joint_path.q_knots) {
        if (!q.allFinite()) {
            if (error) {
                *error = "JointPath contains non-finite knot values.";
            }
            return false;
        }
        if (!mapper.CheckJointVector(q.v, error)) {
            return false;
        }
    }
    if (!request.preferred_segment_durations_s.empty()) {
        if (request.preferred_segment_durations_s.size() + 1 != request.joint_path.q_knots.size()) {
            if (error) {
                *error = "preferred_segment_durations_s size must equal number of path segments.";
            }
            return false;
        }
        for (double duration_s : request.preferred_segment_durations_s) {
            if (!(duration_s >= 0.0) || !std::isfinite(duration_s)) {
                if (error) {
                    *error = "preferred_segment_durations_s contains invalid values.";
                }
                return false;
            }
        }
    }
    return true;
}

double TrajectoryTimeParameterizer::RequiredDurationForDelta(double abs_delta,
                                                             double v_max,
                                                             double a_max,
                                                             double j_max,
                                                             const TimeParameterizerConfig& cfg,
                                                             double* v_ratio,
                                                             double* a_ratio,
                                                             double* j_ratio) {
    return RequiredDurationForProfile(abs_delta,
                                      v_max,
                                      a_max,
                                      j_max,
                                      cfg,
                                      kQuinticMaxVel,
                                      kQuinticMaxAcc,
                                      kQuinticMaxJerk,
                                      v_ratio,
                                      a_ratio,
                                      j_ratio);
}

bool TrajectoryTimeParameterizer::EvaluateQuinticSegment(const Eigen::VectorXd& q0,
                                                         const Eigen::VectorXd& q1,
                                                         double duration_s,
                                                         double local_time_s,
                                                         Eigen::VectorXd* q,
                                                         Eigen::VectorXd* dq,
                                                         Eigen::VectorXd* ddq,
                                                         std::string* error) {
    if (q == nullptr || dq == nullptr || ddq == nullptr) {
        if (error) {
            *error = "EvaluateQuinticSegment received null output pointer.";
        }
        return false;
    }
    if (q0.size() != q1.size()) {
        if (error) {
            *error = "Quintic segment endpoint size mismatch.";
        }
        return false;
    }
    if (!(duration_s > 0.0) || !std::isfinite(duration_s)) {
        if (error) {
            *error = "Quintic segment duration must be > 0.";
        }
        return false;
    }

    const double t = ClampScalar(local_time_s, 0.0, duration_s);
    const double tau = t / duration_s;
    const double tau2 = tau * tau;
    const double tau3 = tau2 * tau;
    const double tau4 = tau3 * tau;
    const double tau5 = tau4 * tau;

    const double s = 10.0 * tau3 - 15.0 * tau4 + 6.0 * tau5;
    const double ds_dt = (30.0 * tau2 - 60.0 * tau3 + 30.0 * tau4) / duration_s;
    const double d2s_dt2 = (60.0 * tau - 180.0 * tau2 + 120.0 * tau3) / (duration_s * duration_s);

    const Eigen::VectorXd delta = q1 - q0;
    *q = q0 + s * delta;
    *dq = ds_dt * delta;
    *ddq = d2s_dt2 * delta;
    return true;
}

bool TrajectoryTimeParameterizer::EvaluateSepticSegment(const Eigen::VectorXd& q0,
                                                        const Eigen::VectorXd& q1,
                                                        const Eigen::VectorXd& dq0,
                                                        const Eigen::VectorXd& dq1,
                                                        const Eigen::VectorXd& ddq0,
                                                        const Eigen::VectorXd& ddq1,
                                                        double duration_s,
                                                        double local_time_s,
                                                        Eigen::VectorXd* q,
                                                        Eigen::VectorXd* dq,
                                                        Eigen::VectorXd* ddq,
                                                        std::string* error) {
    if (q == nullptr || dq == nullptr || ddq == nullptr) {
        if (error) {
            *error = "EvaluateSepticSegment received null output pointer.";
        }
        return false;
    }
    if (q0.size() != q1.size() || dq0.size() != q0.size() || dq1.size() != q0.size() ||
        ddq0.size() != q0.size() || ddq1.size() != q0.size()) {
        if (error) {
            *error = "Septic segment endpoint size mismatch.";
        }
        return false;
    }
    if (!(duration_s > 0.0) || !std::isfinite(duration_s)) {
        if (error) {
            *error = "Septic segment duration must be > 0.";
        }
        return false;
    }

    SepticCoeffMatrix coeffs;
    if (!BuildSepticCoefficients(q0, q1, dq0, dq1, ddq0, ddq1, duration_s, &coeffs, error)) {
        return false;
    }
    Eigen::VectorXd jerk;
    EvaluateSepticCoefficientsAt(coeffs, duration_s, local_time_s, q, dq, ddq, &jerk);
    return true;
}

bool TrajectoryTimeParameterizer::ParameterizeQuintic(const TimeParameterizationRequest& request,
                                                      const JointLimits& limits,
                                                      TimeParameterizationResult* out,
                                                      std::string* error) const {
    out->trajectory.backend = TimeParameterizationBackend::Quintic;
    out->trajectory.points.clear();
    out->trajectory.ruckig_segments.clear();
    out->trajectory.points.reserve(request.joint_path.q_knots.size());

    TimedJointTrajectoryPoint start_point;
    start_point.time_from_start_s = 0.0;
    start_point.q_model = request.joint_path.q_knots.front();
    start_point.dq_model = Eigen::VectorXd::Zero(mapper_.dof());
    start_point.ddq_model = Eigen::VectorXd::Zero(mapper_.dof());
    out->trajectory.points.push_back(start_point);

    double t_accum = 0.0;
    out->report.min_segment_duration_s = std::numeric_limits<double>::infinity();
    out->report.max_segment_duration_s = 0.0;

    for (std::size_t i = 1; i < request.joint_path.q_knots.size(); ++i) {
        const Eigen::VectorXd delta = request.joint_path.q_knots[i].v - request.joint_path.q_knots[i - 1].v;
        double segment_T = request.cfg.min_segment_duration_s;
        double seg_v_ratio = 0.0;
        double seg_a_ratio = 0.0;
        double seg_j_ratio = 0.0;

        for (int j = 0; j < delta.size(); ++j) {
            double v_ratio = 0.0;
            double a_ratio = 0.0;
            double j_ratio = 0.0;
            const double joint_T = RequiredDurationForDelta(std::abs(delta[j]),
                                                            limits.v_max[j],
                                                            limits.a_max[j],
                                                            limits.j_max[j],
                                                            request.cfg,
                                                            &v_ratio,
                                                            &a_ratio,
                                                            &j_ratio);
            if (!std::isfinite(joint_T)) {
                out->report.fail_code = TimeParameterizationFailCode::NumericFailure;
                out->report.reason = "Failed to compute a finite segment duration.";
                if (error) {
                    *error = out->report.reason;
                }
                return false;
            }
            segment_T = std::max(segment_T, joint_T);
            seg_v_ratio = std::max(seg_v_ratio, v_ratio);
            seg_a_ratio = std::max(seg_a_ratio, a_ratio);
            seg_j_ratio = std::max(seg_j_ratio, j_ratio);
        }

        if (segment_T > request.cfg.max_segment_duration_s) {
            out->report.fail_code = TimeParameterizationFailCode::NumericFailure;
            out->report.reason = "A required segment duration exceeds max_segment_duration_s.";
            if (error) {
                *error = out->report.reason;
            }
            return false;
        }

        t_accum += segment_T;
        TimedJointTrajectoryPoint knot_point;
        knot_point.time_from_start_s = t_accum;
        knot_point.q_model = request.joint_path.q_knots[i];
        knot_point.dq_model = Eigen::VectorXd::Zero(mapper_.dof());
        knot_point.ddq_model = Eigen::VectorXd::Zero(mapper_.dof());
        out->trajectory.points.push_back(knot_point);

        out->report.min_segment_duration_s = std::min(out->report.min_segment_duration_s, segment_T);
        out->report.max_segment_duration_s = std::max(out->report.max_segment_duration_s, segment_T);
        out->report.max_v_ratio = std::max(out->report.max_v_ratio, seg_v_ratio);
        out->report.max_a_ratio = std::max(out->report.max_a_ratio, seg_a_ratio);
        out->report.max_j_ratio = std::max(out->report.max_j_ratio, seg_j_ratio);
    }

    if (request.joint_path.q_knots.size() == 1) {
        out->report.min_segment_duration_s = 0.0;
        out->report.max_segment_duration_s = 0.0;
    }

    out->trajectory.total_time_s = t_accum;
    out->report.total_time_s = t_accum;
    out->report.num_output_points = static_cast<int>(out->trajectory.points.size());
    out->report.ok = true;
    out->report.fail_code = TimeParameterizationFailCode::None;
    out->report.reason = "ok";
    out->ok = true;
    return true;
}

bool TrajectoryTimeParameterizer::ParameterizeSeptic(const TimeParameterizationRequest& request,
                                                     const JointLimits& limits,
                                                     TimeParameterizationResult* out,
                                                     std::string* error) const {
    const bool diag_log = std::getenv("SIMDIAG_MOVEL_DIAG_LOG") != nullptr;
    const auto t_total_begin = std::chrono::steady_clock::now();
    const double solve_budget_s = GetSolveBudgetSeconds();
    out->trajectory.backend = TimeParameterizationBackend::Septic;
    out->trajectory.points.clear();
    out->trajectory.ruckig_segments.clear();
    out->debug_knot_q_model.clear();
    out->debug_knot_dq_model.clear();
    out->debug_knot_ddq_model.clear();
    out->debug_segment_durations_s.clear();
    out->debug_selected_velocity_scale = 0.0;
    out->trajectory.points.reserve(request.joint_path.q_knots.size());

    TimedJointTrajectoryPoint start_point;
    start_point.time_from_start_s = 0.0;
    start_point.q_model = request.joint_path.q_knots.front();
    start_point.dq_model = Eigen::VectorXd::Zero(mapper_.dof());
    start_point.ddq_model = Eigen::VectorXd::Zero(mapper_.dof());
    out->trajectory.points.push_back(start_point);

    const double safety_scale = request.cfg.segment_safety_scale;
    const double ruckig_discrete_dt_s = GetRuckigDiscreteControlDtSeconds();
    const bool continuity_priority =
        request.cfg.translation_dominant_terminal_shaping &&
        request.joint_path.q_knots.size() > 2;
    const double ruckig_boundary_margin = GetRuckigBoundaryStateMargin();
    const double continuity_min_knot_scale = continuity_priority
        ? GetEnvDoubleOrDefault("SIMDIAG_CART_CONTINUITY_MIN_KNOT_SCALE", 0.05, 0.0, 1.0)
        : 0.05;
    const double continuity_seed_penalty_weight = continuity_priority
        ? GetEnvDoubleOrDefault("SIMDIAG_CART_CONTINUITY_SEED_LOW_SCALE_WEIGHT", 0.80, 0.05, 8.0)
        : 0.40;
    const double continuity_stop_floor_ratio_septic = continuity_priority
        ? GetEnvDoubleOrDefault("SIMDIAG_CART_CONTINUITY_STOP_FLOOR_RATIO", 0.05, 0.05, 0.90)
        : 0.05;
    const double continuity_low_scale_weight_septic = continuity_priority
        ? GetEnvDoubleOrDefault("SIMDIAG_CART_CONTINUITY_LOW_SCALE_WEIGHT", 0.20, 0.10, 12.0)
        : 0.20;
    if (diag_log && continuity_priority) {
        std::cout << "[MoveLDiag][Time] septic continuity_profile"
                  << " min_knot_scale=" << continuity_min_knot_scale
                  << " stop_floor_ratio=" << continuity_stop_floor_ratio_septic
                  << " low_scale_weight=" << continuity_low_scale_weight_septic
                  << "\n";
    }
    const std::array<double, 6> velocity_scales_all{{1.0, 0.75, 0.50, 0.25, 0.0, 0.0}};
    const bool has_preferred_durations =
        request.preferred_segment_durations_s.size() + 1 == request.joint_path.q_knots.size();
    std::vector<double> septic_duration_seed =
        BuildSegmentDurationSeedFromDisplacement(request.joint_path.q_knots, limits, request.cfg, safety_scale);
    if (has_preferred_durations) {
        const std::vector<double> preferred_seed =
            BuildSegmentDurationSeedFromPreferred(request.preferred_segment_durations_s, request.cfg);
        if (!preferred_seed.empty()) {
            const double preferred_seed_blend = GetEnvDoubleOrDefault(
                "SIMDIAG_RUCKIG_PREFERRED_SEED_BLEND", 0.0, 0.0, 1.0);
            septic_duration_seed = BlendDurationSeeds(septic_duration_seed, preferred_seed, preferred_seed_blend);
        }
    }
    ApplyGlobalDurationSeedLookahead(request.joint_path.q_knots,
                                     limits,
                                     safety_scale,
                                     request.cfg,
                                     &septic_duration_seed);
    std::vector<Eigen::VectorXd> knot_velocities =
        EstimateKnotVelocities(request.joint_path.q_knots, limits, safety_scale, &septic_duration_seed);
    ApplyLookaheadKnotVelocityFloor(request.joint_path.q_knots,
                                    septic_duration_seed,
                                    limits,
                                    request.cfg.ruckig_knot_velocity_max_scale /
                                        std::max(1.0, safety_scale),
                                    &knot_velocities);
    ApplyGlobalKnotVelocityLookahead(request.joint_path.q_knots,
                                     septic_duration_seed,
                                     limits,
                                     safety_scale,
                                     &knot_velocities);
    if (continuity_priority) {
        ApplyPathConsistentKnotVelocityLookahead(request.joint_path.q_knots,
                                                 septic_duration_seed,
                                                 limits,
                                                 safety_scale,
                                                 &knot_velocities);
    }
    bool budget_exceeded = false;

    std::vector<double> velocity_scales(velocity_scales_all.begin(), velocity_scales_all.end());
    if (request.cfg.septic_use_ruckig_duration_seed && request.joint_path.q_knots.size() > 1) {
        struct SeedChoice {
            double scale{0.0};
            double score{std::numeric_limits<double>::infinity()};
            double total_t{0.0};
        };
        std::vector<SeedChoice> seed_choices;
        seed_choices.reserve(velocity_scales_all.size());
        for (double velocity_scale : velocity_scales_all) {
            if (IsSolveBudgetExceeded(t_total_begin, solve_budget_s)) {
                budget_exceeded = true;
                break;
            }
            bool ok = true;
            double lower_bound_total = 0.0;
            std::vector<double> segment_lower_bounds;
            segment_lower_bounds.reserve(request.joint_path.q_knots.size() - 1);
            double max_a_ratio = 0.0;
            double max_j_ratio = 0.0;
            for (std::size_t i = 1; i < request.joint_path.q_knots.size(); ++i) {
                ruckig::InputParameter<0> input(mapper_.dof());
                ruckig::Trajectory<0> ruckig_segment(mapper_.dof());
                ruckig::Ruckig<0> otg(mapper_.dof(),
                                      (ruckig_discrete_dt_s > 1e-6) ? ruckig_discrete_dt_s : -1.0);
                Eigen::VectorXd v0 = velocity_scale * knot_velocities[i - 1];
                Eigen::VectorXd v1 = velocity_scale * knot_velocities[i];
                for (int j = 0; j < mapper_.dof(); ++j) {
                    const double v_lim = std::max(
                        1e-9, ruckig_boundary_margin * (limits.v_max[j] / safety_scale));
                    v0[j] = ClampScalar(v0[j], -v_lim, v_lim);
                    v1[j] = ClampScalar(v1[j], -v_lim, v_lim);
                }
                CopyEigenToStd(request.joint_path.q_knots[i - 1].v, &input.current_position);
                CopyEigenToStd(v0, &input.current_velocity);
                CopyEigenToStd(Eigen::VectorXd::Zero(mapper_.dof()), &input.current_acceleration);
                CopyEigenToStd(request.joint_path.q_knots[i].v, &input.target_position);
                CopyEigenToStd(v1, &input.target_velocity);
                CopyEigenToStd(Eigen::VectorXd::Zero(mapper_.dof()), &input.target_acceleration);
                input.synchronization = ToRuckigSynchronization(request.cfg.ruckig_synchronization);
                for (int j = 0; j < mapper_.dof(); ++j) {
                    input.max_velocity[j] = limits.v_max[j] / safety_scale;
                    input.max_acceleration[j] = limits.a_max[j] / safety_scale;
                    input.max_jerk[j] = limits.j_max[j] / safety_scale;
                }
                input.minimum_duration = request.cfg.min_segment_duration_s;
                ConfigureRuckigDurationDiscretization(&input, ruckig_discrete_dt_s);
                auto try_seed_calculate = [&]() -> bool {
                    try {
                        if (!ValidateRuckigInputWithPolicy(otg, input)) {
                            return false;
                        }
                        return otg.calculate(input, ruckig_segment) >= 0;
                    } catch (...) {
                        return false;
                    }
                };
                bool seed_ok = false;
                try {
                    seed_ok = try_seed_calculate();
                    if (!seed_ok) {
                        // Boundary-derivative fallback: keep position constraints and
                        // relax v/a boundary hints once to avoid false unsat.
                        std::fill(input.current_velocity.begin(), input.current_velocity.end(), 0.0);
                        std::fill(input.current_acceleration.begin(), input.current_acceleration.end(), 0.0);
                        std::fill(input.target_velocity.begin(), input.target_velocity.end(), 0.0);
                        std::fill(input.target_acceleration.begin(), input.target_acceleration.end(), 0.0);
                        seed_ok = try_seed_calculate();
                    }
                } catch (...) {
                    seed_ok = false;
                }
                if (!seed_ok) {
                    ok = false;
                    break;
                }
                const double segment_lb =
                    std::max(request.cfg.min_segment_duration_s, ruckig_segment.get_duration());
                segment_lower_bounds.push_back(segment_lb);
                lower_bound_total += segment_lb;
                std::vector<double> sample_q(mapper_.dof());
                std::vector<double> sample_dq(mapper_.dof());
                std::vector<double> sample_ddq(mapper_.dof());
                std::vector<double> sample_jerk(mapper_.dof());
                const double segment_T = ruckig_segment.get_duration();
                for (int sample = 0; sample <= kRuckigSamplesPerSegment; ++sample) {
                    const double alpha = static_cast<double>(sample) / static_cast<double>(kRuckigSamplesPerSegment);
                    std::size_t section = 0;
                    ruckig_segment.at_time(segment_T * alpha, sample_q, sample_dq, sample_ddq, sample_jerk, section);
                    for (int j = 0; j < mapper_.dof(); ++j) {
                        if (limits.a_max[j] > 0.0) {
                            max_a_ratio = std::max(max_a_ratio, std::abs(sample_ddq[j]) / limits.a_max[j]);
                        }
                        if (limits.j_max[j] > 0.0) {
                            max_j_ratio = std::max(max_j_ratio, std::abs(sample_jerk[j]) / limits.j_max[j]);
                        }
                    }
                }
            }
            if (!ok) {
                continue;
            }
            double preferred_shape_error = 0.0;
            if (has_preferred_durations) {
                const double preferred_total =
                    std::accumulate(request.preferred_segment_durations_s.begin(),
                                    request.preferred_segment_durations_s.end(),
                                    0.0);
                const double target_total = std::max(lower_bound_total, preferred_total);
                const std::vector<double> projected = ProjectPreferredSegmentDurations(
                    request.preferred_segment_durations_s, segment_lower_bounds, target_total);
                preferred_shape_error =
                    ComputeNormalizedDurationMismatch(request.preferred_segment_durations_s, projected);
                lower_bound_total = std::accumulate(projected.begin(), projected.end(), 0.0);
            }
            const double low_velocity_scale_penalty =
                std::max(0.0, continuity_min_knot_scale - velocity_scale);
            const double score =
                lower_bound_total +
                0.30 * preferred_shape_error * std::max(1.0, lower_bound_total) +
                0.20 * max_a_ratio +
                0.10 * max_j_ratio +
                continuity_seed_penalty_weight *
                    low_velocity_scale_penalty * std::max(1.0, lower_bound_total);
            seed_choices.push_back(SeedChoice{velocity_scale, score, lower_bound_total});
        }
        if (budget_exceeded && seed_choices.empty()) {
            velocity_scales.assign(1, velocity_scales_all.front());
        }
        if (!seed_choices.empty()) {
            std::sort(seed_choices.begin(), seed_choices.end(),
                      [](const SeedChoice& a, const SeedChoice& b) {
                          if (std::abs(a.score - b.score) > 1e-9) return a.score < b.score;
                          return a.total_t < b.total_t;
                      });
            velocity_scales.clear();
            velocity_scales.push_back(seed_choices.front().scale);
            for (const SeedChoice& c : seed_choices) {
                if (velocity_scales.size() >= 2) break;
                if (std::abs(c.scale - velocity_scales.front()) > 1e-9) {
                    velocity_scales.push_back(c.scale);
                }
            }
            // Keep robust low-speed fallbacks so septic does not immediately fall back to ruckig.
            for (double fallback_scale : {0.35, 0.20, 0.0}) {
                bool exists = false;
                for (double s : velocity_scales) {
                    if (std::abs(s - fallback_scale) <= 1e-9) {
                        exists = true;
                        break;
                    }
                }
                if (!exists) {
                    velocity_scales.push_back(fallback_scale);
                }
            }
            if (diag_log) {
                std::cout << "[MoveLDiag][Time] ruckig_seed_select primary_scale="
                          << velocity_scales.front()
                          << " fallback_scale="
                          << (velocity_scales.size() > 1 ? velocity_scales[1] : velocity_scales.front())
                          << " candidates=" << seed_choices.size() << "\n";
            }
        }
    }

    bool path_success = false;
    std::string last_failure_reason = "Septic path construction failed.";
    double best_total_time = std::numeric_limits<double>::infinity();
    CandidateQualityRank best_rank;
    std::vector<TimedJointTrajectoryPoint> best_points;
    double best_min_segment_duration = 0.0;
    double best_max_segment_duration = 0.0;
    double best_max_v_ratio = 0.0;
    double best_max_a_ratio = 0.0;
    double best_max_j_ratio = 0.0;
    std::vector<Eigen::VectorXd> best_knot_velocities;
    std::vector<Eigen::VectorXd> best_knot_accels;
    std::vector<double> best_segment_durations;
    double best_velocity_scale = 0.0;

    for (double velocity_scale : velocity_scales) {
        if (IsSolveBudgetExceeded(t_total_begin, solve_budget_s)) {
            budget_exceeded = true;
            last_failure_reason = "Septic planning exceeded solve budget.";
            break;
        }
        const auto t_candidate_begin = std::chrono::steady_clock::now();
        struct SegmentBoundary {
            Eigen::VectorXd v0;
            Eigen::VectorXd v1;
            Eigen::VectorXd a0;
            Eigen::VectorXd a1;
        };

        std::vector<SegmentBoundary> boundaries;
        std::vector<double> segment_lower_bounds;
        boundaries.reserve(request.joint_path.q_knots.size() - 1);
        segment_lower_bounds.reserve(request.joint_path.q_knots.size() - 1);

        bool attempt_success = true;
        double lower_bound_total = 0.0;
        constexpr double kSepticPreferredMaxJRatio = 0.78;
        const double ruckig_boundary_margin = GetRuckigBoundaryStateMargin();
        for (std::size_t i = 1; i < request.joint_path.q_knots.size(); ++i) {
            if (IsSolveBudgetExceeded(t_total_begin, solve_budget_s)) {
                budget_exceeded = true;
                last_failure_reason = "Septic planning exceeded solve budget.";
                attempt_success = false;
                break;
            }
            Eigen::VectorXd v0 = velocity_scale * knot_velocities[i - 1];
            Eigen::VectorXd v1 = velocity_scale * knot_velocities[i];
            const Eigen::VectorXd a0 = Eigen::VectorXd::Zero(mapper_.dof());
            const Eigen::VectorXd a1 = Eigen::VectorXd::Zero(mapper_.dof());

            ruckig::InputParameter<0> input(mapper_.dof());
            ruckig::Trajectory<0> ruckig_segment(mapper_.dof());
            ruckig::Ruckig<0> otg(mapper_.dof(),
                                  (ruckig_discrete_dt_s > 1e-6) ? ruckig_discrete_dt_s : -1.0);
            CopyEigenToStd(request.joint_path.q_knots[i - 1].v, &input.current_position);
            Eigen::VectorXd max_v = Eigen::VectorXd::Zero(mapper_.dof());
            Eigen::VectorXd max_a = Eigen::VectorXd::Zero(mapper_.dof());
            for (int j = 0; j < mapper_.dof(); ++j) {
                max_v[j] = request.cfg.ruckig_velocity_limit_scale * limits.v_max[j] / safety_scale;
                max_a[j] = request.cfg.ruckig_acceleration_limit_scale * limits.a_max[j] / safety_scale;
                input.max_velocity[j] = max_v[j];
                input.max_acceleration[j] = max_a[j];
                input.max_jerk[j] =
                    request.cfg.ruckig_jerk_limit_scale * limits.j_max[j] / safety_scale;
            }
            for (int j = 0; j < mapper_.dof(); ++j) {
                const double v_lim = std::max(1e-9, ruckig_boundary_margin * max_v[j]);
                v0[j] = ClampScalar(v0[j], -v_lim, v_lim);
                v1[j] = ClampScalar(v1[j], -v_lim, v_lim);
            }
            CopyEigenToStd(v0, &input.current_velocity);
            CopyEigenToStd(a0, &input.current_acceleration);
            CopyEigenToStd(request.joint_path.q_knots[i].v, &input.target_position);
            CopyEigenToStd(v1, &input.target_velocity);
            CopyEigenToStd(a1, &input.target_acceleration);
            input.synchronization = ToRuckigSynchronization(request.cfg.ruckig_synchronization);
            input.minimum_duration = request.cfg.min_segment_duration_s;
            ConfigureRuckigDurationDiscretization(&input, ruckig_discrete_dt_s);
            auto try_seed_result = [&]() -> ruckig::Result {
                try {
                    if (!ValidateRuckigInputWithPolicy(otg, input)) {
                        return ruckig::ErrorInvalidInput;
                    }
                    return otg.calculate(input, ruckig_segment);
                } catch (...) {
                    return ruckig::ErrorInvalidInput;
                }
            };

            ruckig::Result result = ruckig::Error;
            try {
                result = try_seed_result();
                if (result < 0) {
                    // Retry once with zero boundary derivatives if original v/a
                    // constraints make this segment unsatisfiable.
                    std::fill(input.current_velocity.begin(), input.current_velocity.end(), 0.0);
                    std::fill(input.current_acceleration.begin(), input.current_acceleration.end(), 0.0);
                    std::fill(input.target_velocity.begin(), input.target_velocity.end(), 0.0);
                    std::fill(input.target_acceleration.begin(), input.target_acceleration.end(), 0.0);
                    result = try_seed_result();
                }
            } catch (const std::exception& ex) {
                last_failure_reason = std::string("Septic seed Ruckig calculate threw: ") + ex.what();
                attempt_success = false;
                break;
            }
            if (result < 0) {
                last_failure_reason = "Septic seed Ruckig failed with result=" + RuckigResultToString(result);
                attempt_success = false;
                break;
            }

            const double segment_lb =
                std::max(request.cfg.min_segment_duration_s, ruckig_segment.get_duration());
            boundaries.push_back(SegmentBoundary{v0, v1, a0, a1});
            segment_lower_bounds.push_back(segment_lb);
            lower_bound_total += segment_lb;
        }
        if (!attempt_success) {
            if (diag_log) {
                const double candidate_ms =
                    std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_candidate_begin).count();
                std::cout << "[MoveLDiag][Time] velocity_scale=" << velocity_scale
                          << " seed_ok=0 candidate_ms=" << candidate_ms
                          << " reason=" << last_failure_reason << "\n";
            }
            continue;
        }

        std::vector<double> target_segment_durations = segment_lower_bounds;
        double preferred_shape_error = 0.0;
        if (has_preferred_durations) {
            const double preferred_total =
                std::accumulate(request.preferred_segment_durations_s.begin(),
                                request.preferred_segment_durations_s.end(),
                                0.0);
            const double mismatch =
                ComputeNormalizedDurationMismatch(request.preferred_segment_durations_s,
                                                  segment_lower_bounds);
            const double target_total =
                std::max(lower_bound_total,
                         std::max(preferred_total, lower_bound_total * ClampScalar(1.0 + 0.12 * mismatch, 1.0, 1.12)));
            target_segment_durations = ProjectPreferredSegmentDurations(
                request.preferred_segment_durations_s, segment_lower_bounds, target_total);
            preferred_shape_error =
                ComputeNormalizedDurationMismatch(request.preferred_segment_durations_s,
                                                  target_segment_durations);
        }

        std::vector<TimedJointTrajectoryPoint> trial_points;
        trial_points.reserve(request.joint_path.q_knots.size());
        std::vector<Eigen::VectorXd> attempt_knot_velocities(request.joint_path.q_knots.size(),
                                                             Eigen::VectorXd::Zero(mapper_.dof()));
        std::vector<double> attempt_segment_durations;
        attempt_segment_durations.reserve(request.joint_path.q_knots.size() - 1);
        if (!attempt_knot_velocities.empty()) {
            attempt_knot_velocities.front() = boundaries.front().v0;
        }
        for (std::size_t i = 1; i < request.joint_path.q_knots.size() - 1; ++i) {
            attempt_knot_velocities[i] = boundaries[i - 1].v1;
        }
        if (!attempt_knot_velocities.empty()) {
            attempt_knot_velocities.back() = boundaries.back().v1;
        }
        std::vector<Eigen::VectorXd> candidate_knot_velocities = attempt_knot_velocities;
        if (candidate_knot_velocities.size() >= 3) {
            constexpr double kKnotMotionThreshold = 2e-4;
            constexpr double kKnotTravelRatio = 1.10;
            for (std::size_t i = 1; i + 1 < candidate_knot_velocities.size(); ++i) {
                for (int j = 0; j < mapper_.dof(); ++j) {
                    const double prev_delta =
                        request.joint_path.q_knots[i].v[j] - request.joint_path.q_knots[i - 1].v[j];
                    const double next_delta =
                        request.joint_path.q_knots[i + 1].v[j] - request.joint_path.q_knots[i].v[j];
                    if (std::abs(prev_delta) < kKnotMotionThreshold ||
                        std::abs(next_delta) < kKnotMotionThreshold ||
                        prev_delta * next_delta <= 0.0) {
                        candidate_knot_velocities[i][j] = 0.0;
                        continue;
                    }
                    const double preferred_sign = (prev_delta >= 0.0) ? 1.0 : -1.0;
                    const double prev_T = std::max(1e-6, target_segment_durations[i - 1]);
                    const double next_T = std::max(1e-6, target_segment_durations[i]);
                    const double max_speed =
                        kKnotTravelRatio *
                        std::min(std::abs(prev_delta) / prev_T, std::abs(next_delta) / next_T);
                    double v = candidate_knot_velocities[i][j];
                    if (std::abs(v) <= 1e-9) {
                        continue;
                    }
                    const double sign = (v >= 0.0) ? 1.0 : -1.0;
                    if (sign != preferred_sign) {
                        candidate_knot_velocities[i][j] = 0.0;
                    } else {
                        candidate_knot_velocities[i][j] =
                            preferred_sign * std::min(std::abs(v), max_speed);
                    }
                }
            }
        }
        ApplyLookaheadKnotVelocityFloor(request.joint_path.q_knots,
                                        target_segment_durations,
                                        limits,
                                        0.70 / std::max(1.0, safety_scale),
                                        &candidate_knot_velocities);

        TimedJointTrajectoryPoint trial_start = start_point;
        trial_start.dq_model = candidate_knot_velocities.front();
        trial_points.push_back(trial_start);

        double t_accum = 0.0;
        double min_segment_duration = std::numeric_limits<double>::infinity();
        double max_segment_duration = 0.0;
        double max_v_ratio = 0.0;
        double max_a_ratio = 0.0;
        double max_j_ratio = 0.0;
        double knot_velocity_continuity = 0.0;
        double interior_stop_penalty = 0.0;
        double monotonic_violation = 0.0;
        int monotonic_zero_crossings = 0;

        for (std::size_t i = 1; i < request.joint_path.q_knots.size(); ++i) {
            const SegmentBoundary& boundary = boundaries[i - 1];
            Eigen::VectorXd working_v0 = trial_points.back().dq_model;
            Eigen::VectorXd working_v1 = candidate_knot_velocities[i];
            const Eigen::VectorXd& a0 = boundary.a0;
            const Eigen::VectorXd& a1 = boundary.a1;
            double segment_T = target_segment_durations[i - 1];
            const bool is_last_segment = (i + 1 == request.joint_path.q_knots.size());
            const bool terminal_closeout =
                is_last_segment && IsSmallTerminalResidualCloseout(request.joint_path.q_knots, i);
            const bool allow_adjust_v0 = (i == 1);
            if (terminal_closeout && i >= 2) {
                const double prev_target_T = target_segment_durations[i - 2];
                segment_T = std::max(segment_T, std::max(0.28, 0.26 * prev_target_T));
            }
            bool seg_ok = false;
            double seg_v_ratio = 0.0;
            double seg_a_ratio = 0.0;
            double seg_j_ratio = 0.0;
            double seg_monotonic_violation = 0.0;
            int seg_monotonic_crossings = 0;
            Eigen::VectorXd seg_joint_violation = Eigen::VectorXd::Zero(mapper_.dof());
            Eigen::VectorXi seg_joint_crossings = Eigen::VectorXi::Zero(mapper_.dof());
            for (int grow = 0; grow < 8 && !seg_ok; ++grow) {
                if ((request.cfg.translation_dominant_terminal_shaping && is_last_segment) || terminal_closeout) {
                    Eigen::VectorXd v0_shaped = working_v0;
                    Eigen::VectorXd v1_shaped = working_v1;
                    ApplyTerminalEntryVelocityLimit(request.joint_path.q_knots[i - 1].v,
                                                    request.joint_path.q_knots[i].v,
                                                    segment_T,
                                                    &v0_shaped);
                    ApplyTerminalCriticalJointMonotonicClamp(request.joint_path.q_knots[i - 1].v,
                                                              request.joint_path.q_knots[i].v,
                                                              segment_T,
                                                              &v0_shaped,
                                                              &v1_shaped);
                    if (allow_adjust_v0) {
                        working_v0 = v0_shaped;
                    }
                    working_v1 = v1_shaped;
                }
                ClampSegmentBoundaryVelocityByDisplacement(request.joint_path.q_knots[i - 1].v,
                                                          request.joint_path.q_knots[i].v,
                                                          segment_T,
                                                          allow_adjust_v0,
                                                          &working_v0,
                                                          &working_v1);
                SepticCoeffMatrix coeffs;
                std::string coeff_error;
                if (!BuildSepticCoefficients(request.joint_path.q_knots[i - 1].v,
                                             request.joint_path.q_knots[i].v,
                                             working_v0,
                                             working_v1,
                                             a0,
                                             a1,
                                             segment_T,
                                             &coeffs,
                                             &coeff_error)) {
                    last_failure_reason = coeff_error;
                    attempt_success = false;
                    break;
                }

                seg_v_ratio = 0.0;
                seg_a_ratio = 0.0;
                seg_j_ratio = 0.0;
                seg_monotonic_violation = 0.0;
                seg_monotonic_crossings = 0;
                seg_joint_violation.setZero();
                seg_joint_crossings.setZero();
                seg_ok = true;
                for (int sample = 0; sample <= kRuckigSamplesPerSegment; ++sample) {
                    const double alpha = static_cast<double>(sample) / static_cast<double>(kRuckigSamplesPerSegment);
                    Eigen::VectorXd sq, sdq, sddq, sjerk;
                    EvaluateSepticCoefficientsAt(coeffs, segment_T, segment_T * alpha, &sq, &sdq, &sddq, &sjerk);
                    for (int j = 0; j < mapper_.dof(); ++j) {
                        if (limits.v_max[j] > 0.0) {
                            seg_v_ratio = std::max(seg_v_ratio, std::abs(sdq[j]) / limits.v_max[j]);
                        }
                        if (limits.a_max[j] > 0.0) {
                            seg_a_ratio = std::max(seg_a_ratio, std::abs(sddq[j]) / limits.a_max[j]);
                        }
                        if (limits.j_max[j] > 0.0) {
                            seg_j_ratio = std::max(seg_j_ratio, std::abs(sjerk[j]) / limits.j_max[j]);
                        }
                    }
                }
                const SepticMonotonicStats mono =
                    EvaluateSepticMonotonicStats(coeffs,
                                                 segment_T,
                                                 request.joint_path.q_knots[i - 1].v,
                                                 request.joint_path.q_knots[i].v);
                seg_monotonic_violation = mono.worst_violation;
                seg_monotonic_crossings = mono.zero_crossings;
                seg_joint_violation = mono.worst_violation_per_joint;
                seg_joint_crossings = mono.zero_crossings_per_joint;
                const bool monotonic_ok = seg_monotonic_violation <= 1e-4 && seg_monotonic_crossings == 0;
                if (seg_v_ratio <= 1.0 + 1e-6 && seg_a_ratio <= 1.0 + 1e-6 &&
                    seg_j_ratio <= 1.0 + 1e-6 && monotonic_ok &&
                    seg_j_ratio <= kSepticPreferredMaxJRatio + 1e-6) {
                    seg_ok = true;
                } else {
                    seg_ok = false;
                    if (!monotonic_ok) {
                        bool shrunk_any = false;
                        for (int j = 0; j < mapper_.dof(); ++j) {
                            if (seg_joint_violation[j] <= 1e-5 && seg_joint_crossings[j] == 0) {
                                continue;
                            }
                            const double qdelta =
                                request.joint_path.q_knots[i].v[j] - request.joint_path.q_knots[i - 1].v[j];
                            const double preferred_sign = (qdelta >= 0.0) ? 1.0 : -1.0;
                            const bool shrink_v0 =
                                std::abs(working_v0[j]) > 1e-8 &&
                                ((working_v0[j] > 0.0) ? 1.0 : -1.0) == preferred_sign;
                            const bool shrink_v1 =
                                std::abs(working_v1[j]) > 1e-8 &&
                                ((working_v1[j] > 0.0) ? 1.0 : -1.0) == preferred_sign;
                            const bool preserve_last_segment_flow =
                                is_last_segment && std::abs(qdelta) > 1e-2;
                            if (shrink_v0) {
                                if (allow_adjust_v0 && !preserve_last_segment_flow) {
                                    working_v0[j] *= 0.50;
                                    shrunk_any = true;
                                }
                            }
                            if (shrink_v1) {
                                working_v1[j] *= 0.50;
                                shrunk_any = true;
                            }
                        }
                        if (!shrunk_any) {
                            working_v1 *= 0.6;
                            if (allow_adjust_v0) {
                                working_v0 *= 0.6;
                            }
                        }
                        segment_T *= 1.04;
                    } else if (seg_j_ratio > kSepticPreferredMaxJRatio + 1e-6) {
                        const double excess =
                            (seg_j_ratio - kSepticPreferredMaxJRatio) /
                            std::max(1e-6, 1.0 - kSepticPreferredMaxJRatio);
                        const double jerk_growth =
                            ClampScalar(1.08 + 0.10 * excess, 1.08, 1.18);
                        segment_T *= jerk_growth;
                    } else {
                        segment_T *= 1.12;
                    }
                }
            }
            if (!attempt_success) {
                break;
            }
            if (!seg_ok || segment_T > request.cfg.max_segment_duration_s) {
                last_failure_reason = "Septic segment scaling exceeded limits.";
                attempt_success = false;
                break;
            }

            t_accum += segment_T;
            trial_points.back().dq_model = working_v0;
            trial_points.back().ddq_model = a0;
            TimedJointTrajectoryPoint knot_point;
            knot_point.time_from_start_s = t_accum;
            knot_point.q_model = request.joint_path.q_knots[i];
            knot_point.dq_model = working_v1;
            knot_point.ddq_model = a1;
            trial_points.push_back(knot_point);
            attempt_knot_velocities[i - 1] = working_v0;
            attempt_knot_velocities[i] = working_v1;
            candidate_knot_velocities[i] = working_v1;
            attempt_segment_durations.push_back(segment_T);

            min_segment_duration = std::min(min_segment_duration, segment_T);
            max_segment_duration = std::max(max_segment_duration, segment_T);
            max_v_ratio = std::max(max_v_ratio, seg_v_ratio);
            max_a_ratio = std::max(max_a_ratio, seg_a_ratio);
            max_j_ratio = std::max(max_j_ratio, seg_j_ratio);
            knot_velocity_continuity += (working_v1 - working_v0).norm();
            monotonic_violation = std::max(monotonic_violation, seg_monotonic_violation);
            monotonic_zero_crossings += seg_monotonic_crossings;
        }

        if (!attempt_success) {
            if (diag_log) {
                const double candidate_ms =
                    std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_candidate_begin).count();
                std::cout << "[MoveLDiag][Time] velocity_scale=" << velocity_scale
                          << " path_ok=0 candidate_ms=" << candidate_ms
                          << " reason=" << last_failure_reason << "\n";
            }
            continue;
        }
        if (!trial_points.empty()) {
            trial_points.front().dq_model = Eigen::VectorXd::Zero(mapper_.dof());
            trial_points.back().dq_model = Eigen::VectorXd::Zero(mapper_.dof());
            trial_points.front().ddq_model = Eigen::VectorXd::Zero(mapper_.dof());
            trial_points.back().ddq_model = Eigen::VectorXd::Zero(mapper_.dof());
        }
        interior_stop_penalty =
            ComputeInteriorStopPenalty(request.joint_path.q_knots,
                                       attempt_knot_velocities,
                                       attempt_segment_durations);
        const double speed_floor_penalty =
            ComputeSpeedFloorPenalty(request.joint_path.q_knots,
                                     attempt_knot_velocities,
                                     attempt_segment_durations);
        const double velocity_flip_penalty =
            ComputeVelocityFlipPenalty(request.joint_path.q_knots,
                                       attempt_knot_velocities,
                                       attempt_segment_durations);
        const bool has_stop_violation =
            HasInteriorStopViolation(request.joint_path.q_knots,
                                     attempt_knot_velocities,
                                     attempt_segment_durations,
                                     continuity_stop_floor_ratio_septic);
        const double duration_roughness_penalty =
            ComputeDurationRoughnessPenalty(attempt_segment_durations);
        path_success = true;
        const double low_velocity_scale_penalty =
            std::max(0.0, continuity_min_knot_scale - velocity_scale);
        const double soft_score =
            0.03 * t_accum +
            0.10 * knot_velocity_continuity +
            0.30 * max_a_ratio +
            0.30 * max_j_ratio +
            0.03 * max_v_ratio +
            0.10 * duration_roughness_penalty +
            0.60 * preferred_shape_error * std::max(1.0, t_accum) +
            continuity_low_scale_weight_septic * low_velocity_scale_penalty;
        CandidateQualityRank rank;
        rank.stop_violation = has_stop_violation ? 1 : 0;
        rank.monotonic_zero_crossings = monotonic_zero_crossings;
        rank.boundary_relaxed_segments = 0;
        rank.monotonic_violation = monotonic_violation;
        rank.velocity_flip_penalty = velocity_flip_penalty;
        rank.interior_stop_penalty = interior_stop_penalty;
        rank.speed_floor_penalty = speed_floor_penalty;
        rank.continuity_penalty = 0.0;
        rank.soft_score = soft_score;
        rank.total_time = t_accum;
        rank.velocity_scale = velocity_scale;
        if (IsCandidateRankBetter(rank, best_rank)) {
            best_rank = rank;
            best_total_time = t_accum;
            best_points = std::move(trial_points);
            best_segment_durations = std::move(attempt_segment_durations);
            best_velocity_scale = velocity_scale;
            best_min_segment_duration = min_segment_duration;
            best_max_segment_duration = max_segment_duration;
            best_max_v_ratio = max_v_ratio;
            best_max_a_ratio = max_a_ratio;
            best_max_j_ratio = max_j_ratio;
            best_knot_velocities = attempt_knot_velocities;
            best_knot_accels.resize(request.joint_path.q_knots.size(),
                                    Eigen::VectorXd::Zero(mapper_.dof()));
            if (!best_knot_velocities.empty()) {
                best_knot_velocities.front().setZero();
                best_knot_velocities.back().setZero();
            }
        }
        if (diag_log) {
            const double candidate_ms =
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_candidate_begin).count();
            std::cout << "[MoveLDiag][Time] velocity_scale=" << velocity_scale
                      << " segments=" << (request.joint_path.q_knots.size() - 1)
                      << " best_soft=" << best_rank.soft_score
                      << " best_stop=" << best_rank.stop_violation
                      << " best_crossings=" << best_rank.monotonic_zero_crossings
                      << " trial_total_t=" << t_accum
                      << " max_v=" << max_v_ratio
                      << " max_a=" << max_a_ratio
                      << " max_j=" << max_j_ratio
                      << " monotonic_crossings=" << monotonic_zero_crossings
                      << " candidate_ms=" << candidate_ms << "\n";
        }
        if (budget_exceeded) {
            break;
        }
    }

    if (!path_success) {
        out->report.fail_code = TimeParameterizationFailCode::NumericFailure;
        out->report.reason = budget_exceeded
                                 ? "Septic planning exceeded solve budget (" +
                                       std::to_string(solve_budget_s) + " s)."
                                 : last_failure_reason;
        if (error) {
            *error = out->report.reason;
        }
        return false;
    }

    out->trajectory.points = std::move(best_points);
    if (request.joint_path.q_knots.size() == 1) {
        out->report.min_segment_duration_s = 0.0;
        out->report.max_segment_duration_s = 0.0;
    } else {
        out->report.min_segment_duration_s = best_min_segment_duration;
        out->report.max_segment_duration_s = best_max_segment_duration;
    }
    out->report.max_v_ratio = best_max_v_ratio;
    out->report.max_a_ratio = best_max_a_ratio;
    out->report.max_j_ratio = best_max_j_ratio;
    out->trajectory.total_time_s = best_total_time;
    out->report.total_time_s = best_total_time;
    out->report.num_output_points = static_cast<int>(out->trajectory.points.size());
    out->debug_knot_q_model = request.joint_path.q_knots;
    out->debug_knot_dq_model = std::move(best_knot_velocities);
    out->debug_knot_ddq_model = std::move(best_knot_accels);
    out->debug_segment_durations_s = std::move(best_segment_durations);
    out->debug_selected_velocity_scale = best_velocity_scale;
    out->report.ok = true;
    out->report.fail_code = TimeParameterizationFailCode::None;
    out->report.reason = "ok";
    out->ok = true;
    if (diag_log) {
        const double total_ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_total_begin).count();
        std::cout << "[MoveLDiag][Time] total_ms=" << total_ms
                  << " selected_velocity_scale=" << best_velocity_scale
                  << " total_t=" << best_total_time
                  << " points=" << out->report.num_output_points << "\n";
    }
    return true;
}

bool TrajectoryTimeParameterizer::ParameterizeRuckig(const TimeParameterizationRequest& request,
                                                     const JointLimits& limits,
                                                     TimeParameterizationResult* out,
                                                     std::string* error) const {
    const bool diag_log = std::getenv("SIMDIAG_MOVEL_DIAG_LOG") != nullptr;
    const auto t_total_begin = std::chrono::steady_clock::now();
    const double solve_budget_s = GetSolveBudgetSeconds();
    out->trajectory.backend = TimeParameterizationBackend::Ruckig;
    out->trajectory.points.clear();
    out->trajectory.ruckig_segments.clear();
    out->debug_knot_q_model.clear();
    out->debug_knot_dq_model.clear();
    out->debug_knot_ddq_model.clear();
    out->debug_segment_durations_s.clear();
    out->debug_selected_velocity_scale = 0.0;
    out->trajectory.points.reserve(request.joint_path.q_knots.size());
    if (request.joint_path.q_knots.size() > 1) {
        out->trajectory.ruckig_segments.reserve(request.joint_path.q_knots.size() - 1);
    }

    TimedJointTrajectoryPoint start_point;
    start_point.time_from_start_s = 0.0;
    start_point.q_model = request.joint_path.q_knots.front();
    start_point.dq_model = Eigen::VectorXd::Zero(mapper_.dof());
    start_point.ddq_model = Eigen::VectorXd::Zero(mapper_.dof());
    out->trajectory.points.push_back(start_point);
    out->debug_knot_q_model.push_back(start_point.q_model);
    out->debug_knot_dq_model.push_back(start_point.dq_model);
    out->debug_knot_ddq_model.push_back(start_point.ddq_model);

    if (request.joint_path.q_knots.size() == 1) {
        out->trajectory.total_time_s = 0.0;
        out->report.min_segment_duration_s = 0.0;
        out->report.max_segment_duration_s = 0.0;
        out->report.total_time_s = 0.0;
        out->report.num_output_points = 1;
        out->report.ok = true;
        out->report.fail_code = TimeParameterizationFailCode::None;
        out->report.reason = "ok";
        out->ok = true;
        return true;
    }

    const double safety_scale = request.cfg.segment_safety_scale;
    const double ruckig_discrete_dt_s = GetRuckigDiscreteControlDtSeconds();
    const bool ruckig_update_diag_enable =
        GetEnvBoolOrDefault("SIMDIAG_RUCKIG_UPDATE_DIAG_ENABLE", false);
    const double ruckig_boundary_margin = GetRuckigBoundaryStateMargin();
    const bool ruckig_update_diag_log =
        ruckig_update_diag_enable && GetEnvBoolOrDefault("SIMDIAG_RUCKIG_UPDATE_DIAG_LOG", false);
    const bool use_ruckig_update_solver =
        GetEnvBoolOrDefault("SIMDIAG_RUCKIG_USE_UPDATE_SOLVER", true) &&
        (ruckig_discrete_dt_s > 1e-6);
    const bool enable_knot_velocity = request.cfg.ruckig_enable_knot_velocity;
    const bool continuity_priority =
        enable_knot_velocity &&
        request.joint_path.q_knots.size() > 2;
    const double continuity_min_knot_scale = continuity_priority
        ? GetEnvDoubleOrDefault("SIMDIAG_CART_CONTINUITY_MIN_KNOT_SCALE", 0.60, 0.0, 1.0)
        : 0.05;
    const double continuity_stop_floor_ratio_ruckig = continuity_priority
        ? GetEnvDoubleOrDefault("SIMDIAG_CART_CONTINUITY_STOP_FLOOR_RATIO", 0.05, 0.05, 0.95)
        : 0.05;
    const double continuity_low_scale_weight_ruckig = continuity_priority
        ? GetEnvDoubleOrDefault("SIMDIAG_CART_CONTINUITY_LOW_SCALE_WEIGHT", 4.00, 0.10, 20.0)
        : 0.20;
    const double knot_velocity_max_scale = request.cfg.ruckig_knot_velocity_max_scale;
    std::vector<double> duration_seed =
        BuildSegmentDurationSeedFromDisplacement(request.joint_path.q_knots, limits, request.cfg, safety_scale);
    if (request.preferred_segment_durations_s.size() + 1 == request.joint_path.q_knots.size()) {
        const std::vector<double> preferred_seed =
            BuildSegmentDurationSeedFromPreferred(request.preferred_segment_durations_s, request.cfg);
        if (!preferred_seed.empty()) {
            const double preferred_seed_blend = GetEnvDoubleOrDefault(
                "SIMDIAG_RUCKIG_PREFERRED_SEED_BLEND", 0.0, 0.0, 1.0);
            duration_seed = BlendDurationSeeds(duration_seed, preferred_seed, preferred_seed_blend);
        }
    }
    ApplyGlobalDurationSeedLookahead(request.joint_path.q_knots,
                                     limits,
                                     safety_scale,
                                     request.cfg,
                                     &duration_seed);
    const std::vector<Eigen::VectorXd> knot_velocities = [&]() {
        if (!enable_knot_velocity) {
            return std::vector<Eigen::VectorXd>(request.joint_path.q_knots.size(),
                                                Eigen::VectorXd::Zero(mapper_.dof()));
        }
        std::vector<Eigen::VectorXd> v =
            EstimateKnotVelocities(request.joint_path.q_knots, limits, safety_scale, &duration_seed);
        if (v.size() >= 3) {
            ApplyLookaheadKnotVelocityFloor(request.joint_path.q_knots,
                                            duration_seed,
                                            limits,
                                            request.cfg.ruckig_knot_velocity_max_scale /
                                                std::max(1.0, safety_scale),
                                            &v);
            ApplyGlobalKnotVelocityLookahead(request.joint_path.q_knots,
                                             duration_seed,
                                             limits,
                                             safety_scale,
                                             &v);
            if (request.cfg.translation_dominant_terminal_shaping) {
                ApplyPathConsistentKnotVelocityLookahead(request.joint_path.q_knots,
                                                         duration_seed,
                                                         limits,
                                                         safety_scale,
                                                         &v);
            }
        }
        return v;
    }();
    const std::vector<double> velocity_scales = BuildRuckigVelocityScaleCandidates(
        enable_knot_velocity, knot_velocity_max_scale);
    std::vector<double> continuity_primary_scales;
    continuity_primary_scales.reserve(velocity_scales.size());
    if (continuity_priority) {
        for (double s : velocity_scales) {
            if (s + 1e-9 >= continuity_min_knot_scale) {
                continuity_primary_scales.push_back(s);
            }
        }
    }
    if (diag_log && continuity_priority) {
        std::cout << "[MoveLDiag][Time] ruckig continuity_profile"
                  << " min_knot_scale=" << continuity_min_knot_scale
                  << " stop_floor_ratio=" << continuity_stop_floor_ratio_ruckig
                  << " low_scale_weight=" << continuity_low_scale_weight_ruckig
                  << "\n";
    }

    bool path_success = false;
    bool budget_exceeded = false;
    std::string last_failure_reason = "Ruckig path construction failed.";
    double best_total_time = std::numeric_limits<double>::infinity();
    CandidateQualityRank best_rank;
    std::vector<ruckig::Trajectory<0>> best_segments;
    std::vector<TimedJointTrajectoryPoint> best_points;
    std::vector<double> best_segment_durations;
    std::vector<Eigen::VectorXd> best_knot_velocities;
    std::vector<Eigen::VectorXd> best_knot_accels;
    double best_velocity_scale = 0.0;
    double best_min_segment_duration = 0.0;
    double best_max_segment_duration = 0.0;
    double best_max_v_ratio = 0.0;
    double best_max_a_ratio = 0.0;
    double best_max_j_ratio = 0.0;

    constexpr double kBoundaryTolQ = 2e-8;
    constexpr double kBoundaryTolDq = 2e-7;
    constexpr double kBoundaryTolDdq = 2e-6;
    const double boundary_hard_dq_jump_max = GetEnvDoubleOrDefault(
        "SIMDIAG_RUCKIG_BOUNDARY_DQ_JUMP_MAX", 0.05, 0.0, 2.0);
    const double boundary_hard_ddq_jump_max = GetEnvDoubleOrDefault(
        "SIMDIAG_RUCKIG_BOUNDARY_DDQ_JUMP_MAX", 1.0, 0.0, 50.0);
    const Eigen::VectorXd zero_vec = Eigen::VectorXd::Zero(mapper_.dof());

    const bool use_two_pass_velocity_search =
        continuity_priority &&
        !continuity_primary_scales.empty() &&
        continuity_primary_scales.size() < velocity_scales.size();
    const int velocity_search_passes = use_two_pass_velocity_search ? 2 : 1;
    for (int pass = 0; pass < velocity_search_passes; ++pass) {
        const std::vector<double>& scales_this_pass =
            (use_two_pass_velocity_search && pass == 0) ? continuity_primary_scales : velocity_scales;
        bool pass_success = false;
        for (double velocity_scale : scales_this_pass) {
            if (IsSolveBudgetExceeded(t_total_begin, solve_budget_s)) {
                budget_exceeded = true;
                last_failure_reason = "Ruckig planning exceeded solve budget.";
                break;
            }
            std::vector<Eigen::VectorXd> trial_base_knot_velocities = knot_velocities;
            for (Eigen::VectorXd& v : trial_base_knot_velocities) {
                v *= velocity_scale;
            }
            const std::vector<Eigen::VectorXd> trial_base_knot_accels =
                EstimateKnotAccelerations(request.joint_path.q_knots,
                                          trial_base_knot_velocities,
                                          limits,
                                          safety_scale,
                                          &duration_seed);
        std::vector<ruckig::Trajectory<0>> trial_segments;
        std::vector<double> trial_segment_durations;
        std::vector<TimedJointTrajectoryPoint> trial_points;
        std::vector<Eigen::VectorXd> trial_knot_velocities(
            request.joint_path.q_knots.size(), Eigen::VectorXd::Zero(mapper_.dof()));
        std::vector<Eigen::VectorXd> trial_knot_accels(
            request.joint_path.q_knots.size(), Eigen::VectorXd::Zero(mapper_.dof()));

        trial_segments.reserve(request.joint_path.q_knots.size() - 1);
        trial_segment_durations.reserve(request.joint_path.q_knots.size() - 1);
        trial_points.reserve(request.joint_path.q_knots.size());

        Eigen::VectorXd current_q = request.joint_path.q_knots.front().v;
        Eigen::VectorXd current_dq = trial_base_knot_velocities.front();
        Eigen::VectorXd current_ddq =
            trial_base_knot_accels.empty() ? Eigen::VectorXd::Zero(mapper_.dof()) : trial_base_knot_accels.front();

        TimedJointTrajectoryPoint trial_start = start_point;
        trial_start.q_model = QModel(current_q);
        trial_start.dq_model = current_dq;
        trial_start.ddq_model = current_ddq;
        trial_points.push_back(trial_start);
        trial_knot_velocities.front() = current_dq;
        trial_knot_accels.front() = current_ddq;

        double t_accum = 0.0;
        double min_segment_duration = std::numeric_limits<double>::infinity();
        double max_segment_duration = 0.0;
        double max_v_ratio = 0.0;
        double max_a_ratio = 0.0;
        double max_j_ratio = 0.0;
        int update_diag_steps = 0;
        int update_diag_new_calculations = 0;
        double update_diag_calc_us_sum = 0.0;
        double update_diag_calc_us_max = 0.0;
        double knot_velocity_continuity = 0.0;
        double max_boundary_q_jump = 0.0;
        double max_boundary_dq_jump = 0.0;
        double max_boundary_ddq_jump = 0.0;
        int boundary_relaxed_segments = 0;
        bool attempt_success = true;
        const double relaxed_vel_blend = ClampScalar(
            GetEnvDoubleOrDefault("SIMDIAG_RUCKIG_BOUNDARY_RELAX_V_BLEND", 0.0, 0.0, 1.0), 0.0, 1.0);
        const double relaxed_acc_blend = ClampScalar(
            GetEnvDoubleOrDefault("SIMDIAG_RUCKIG_BOUNDARY_RELAX_A_BLEND", 0.0, 0.0, 1.0), 0.0, 1.0);

        for (std::size_t i = 1; i < request.joint_path.q_knots.size(); ++i) {
            if (IsSolveBudgetExceeded(t_total_begin, solve_budget_s)) {
                budget_exceeded = true;
                last_failure_reason = "Ruckig planning exceeded solve budget.";
                attempt_success = false;
                break;
            }
            ruckig::InputParameter<0> input(mapper_.dof());
            ruckig::Trajectory<0> segment_trajectory(mapper_.dof());
            ruckig::Ruckig<0> otg(mapper_.dof(),
                                  (ruckig_discrete_dt_s > 1e-6) ? ruckig_discrete_dt_s : -1.0);

            CopyEigenToStd(current_q, &input.current_position);
            CopyEigenToStd(request.joint_path.q_knots[i].v, &input.target_position);
            Eigen::VectorXd target_dq = trial_base_knot_velocities[i];
            if (i + 1 == request.joint_path.q_knots.size()) {
                target_dq.setZero();
            }
            Eigen::VectorXd target_ddq =
                (i + 1 == request.joint_path.q_knots.size() || i >= trial_base_knot_accels.size())
                    ? Eigen::VectorXd::Zero(mapper_.dof())
                    : trial_base_knot_accels[i];
            input.synchronization = ToRuckigSynchronization(request.cfg.ruckig_synchronization);

            Eigen::VectorXd max_v = Eigen::VectorXd::Zero(mapper_.dof());
            Eigen::VectorXd max_a = Eigen::VectorXd::Zero(mapper_.dof());
            for (int j = 0; j < mapper_.dof(); ++j) {
                max_v[j] = request.cfg.ruckig_velocity_limit_scale * limits.v_max[j] / safety_scale;
                max_a[j] = request.cfg.ruckig_acceleration_limit_scale * limits.a_max[j] / safety_scale;
                input.max_velocity[j] = max_v[j];
                input.max_acceleration[j] = max_a[j];
                input.max_jerk[j] =
                    request.cfg.ruckig_jerk_limit_scale * limits.j_max[j] / safety_scale;
            }
            for (int j = 0; j < mapper_.dof(); ++j) {
                const double v_lim = std::max(1e-9, ruckig_boundary_margin * max_v[j]);
                const double a_lim = std::max(1e-9, ruckig_boundary_margin * max_a[j]);
                current_dq[j] = ClampScalar(current_dq[j], -v_lim, v_lim);
                current_ddq[j] = ClampScalar(current_ddq[j], -a_lim, a_lim);
                target_dq[j] = ClampScalar(target_dq[j], -v_lim, v_lim);
                target_ddq[j] = ClampScalar(target_ddq[j], -a_lim, a_lim);
            }
            CopyEigenToStd(current_dq, &input.current_velocity);
            CopyEigenToStd(current_ddq, &input.current_acceleration);
            CopyEigenToStd(target_dq, &input.target_velocity);
            CopyEigenToStd(target_ddq, &input.target_acceleration);
            input.minimum_duration = request.cfg.min_segment_duration_s;
            ConfigureRuckigDurationDiscretization(&input, ruckig_discrete_dt_s);
            auto solve_with_current_boundary = [&](std::string* solve_error_out,
                                                   RuckigUpdateRolloutDiag* diag_out) -> bool {
                try {
                    if (!ValidateRuckigInputWithPolicy(otg, input)) {
                        if (solve_error_out) {
                            *solve_error_out = "Ruckig input validation failed.";
                        }
                        return false;
                    }
                    return SolveRuckigSegmentTrajectory(&otg,
                                                        input,
                                                        use_ruckig_update_solver,
                                                        &segment_trajectory,
                                                        diag_out,
                                                        solve_error_out);
                } catch (const std::exception& ex) {
                    if (solve_error_out) {
                        *solve_error_out = std::string("Ruckig input validation threw: ") + ex.what();
                    }
                    return false;
                } catch (...) {
                    if (solve_error_out) {
                        *solve_error_out = "Ruckig input validation threw: unknown exception.";
                    }
                    return false;
                }
            };

            RuckigUpdateRolloutDiag segment_diag;
            std::string solve_error;
            bool segment_ok = false;
            bool segment_used_relaxed_boundary = false;
            try {
                segment_ok = solve_with_current_boundary(&solve_error, &segment_diag);
                if (!segment_ok) {
                    // Retry 1: relax boundary derivatives toward zero instead of
                    // hard-resetting immediately. This keeps segment continuity
                    // tighter and reduces stop-go ripple artifacts.
                    const auto saved_current_velocity = input.current_velocity;
                    const auto saved_current_acceleration = input.current_acceleration;
                    const auto saved_target_velocity = input.target_velocity;
                    const auto saved_target_acceleration = input.target_acceleration;
                    for (std::size_t j = 0; j < input.current_velocity.size(); ++j) {
                        input.current_velocity[j] *= relaxed_vel_blend;
                        input.target_velocity[j] *= relaxed_vel_blend;
                        input.current_acceleration[j] *= relaxed_acc_blend;
                        input.target_acceleration[j] *= relaxed_acc_blend;
                    }
                    segment_ok = solve_with_current_boundary(&solve_error, &segment_diag);
                    if (segment_ok) {
                        segment_used_relaxed_boundary = true;
                    } else {
                        input.current_velocity = saved_current_velocity;
                        input.current_acceleration = saved_current_acceleration;
                        input.target_velocity = saved_target_velocity;
                        input.target_acceleration = saved_target_acceleration;
                    }
                }
                if (!segment_ok) {
                    // Retry 2: full boundary reset as last resort for robustness.
                    std::fill(input.current_velocity.begin(), input.current_velocity.end(), 0.0);
                    std::fill(input.current_acceleration.begin(), input.current_acceleration.end(), 0.0);
                    std::fill(input.target_velocity.begin(), input.target_velocity.end(), 0.0);
                    std::fill(input.target_acceleration.begin(), input.target_acceleration.end(), 0.0);
                    segment_ok = solve_with_current_boundary(&solve_error, &segment_diag);
                    if (segment_ok) {
                        segment_used_relaxed_boundary = true;
                    }
                }
            } catch (const std::exception& ex) {
                last_failure_reason = std::string("Ruckig input validation threw: ") + ex.what();
                attempt_success = false;
                break;
            }
            if (!segment_ok) {
                last_failure_reason = solve_error.empty() ? "Ruckig segment solve failed." : solve_error;
                attempt_success = false;
                break;
            }
            if (segment_used_relaxed_boundary) {
                ++boundary_relaxed_segments;
            }

            if (use_ruckig_update_solver) {
                update_diag_steps += segment_diag.steps;
                update_diag_new_calculations += segment_diag.new_calculations;
                update_diag_calc_us_sum += segment_diag.calc_us_sum;
                update_diag_calc_us_max = std::max(update_diag_calc_us_max, segment_diag.calc_us_max);
            } else if (ruckig_update_diag_enable) {
                std::string rollout_error;
                if (!RunRuckigUpdateRollout(input,
                                            mapper_.dof(),
                                            ruckig_discrete_dt_s,
                                            &segment_diag,
                                            &rollout_error)) {
                    last_failure_reason = rollout_error;
                    attempt_success = false;
                    break;
                }
                update_diag_steps += segment_diag.steps;
                update_diag_new_calculations += segment_diag.new_calculations;
                update_diag_calc_us_sum += segment_diag.calc_us_sum;
                update_diag_calc_us_max = std::max(update_diag_calc_us_max, segment_diag.calc_us_max);
            }

            const double segment_T = segment_trajectory.get_duration();
            if (!(segment_T >= request.cfg.min_segment_duration_s) || !std::isfinite(segment_T)) {
                last_failure_reason = "Ruckig returned an invalid segment duration.";
                attempt_success = false;
                break;
            }
            if (segment_T > request.cfg.max_segment_duration_s) {
                last_failure_reason = "A required Ruckig segment duration exceeds max_segment_duration_s.";
                attempt_success = false;
                break;
            }

            RuckigSampleState state_start;
            RuckigSampleState state_end;
            std::string sample_error;
            if (!SampleRuckigStateAt(segment_trajectory, mapper_.dof(), 0.0, &state_start, &sample_error) ||
                !SampleRuckigStateAt(segment_trajectory, mapper_.dof(), segment_T, &state_end, &sample_error)) {
                last_failure_reason = sample_error;
                attempt_success = false;
                break;
            }

            const double boundary_q_jump = MaxAbsDiff(state_start.q, current_q);
            const double boundary_dq_jump = MaxAbsDiff(state_start.dq, current_dq);
            const double boundary_ddq_jump = MaxAbsDiff(state_start.ddq, current_ddq);
            if (!std::isfinite(boundary_q_jump) || !std::isfinite(boundary_dq_jump) ||
                !std::isfinite(boundary_ddq_jump)) {
                last_failure_reason = "Ruckig boundary state dimensions are inconsistent.";
                attempt_success = false;
                break;
            }
            max_boundary_q_jump = std::max(max_boundary_q_jump, boundary_q_jump);
            max_boundary_dq_jump = std::max(max_boundary_dq_jump, boundary_dq_jump);
            max_boundary_ddq_jump = std::max(max_boundary_ddq_jump, boundary_ddq_jump);

            trial_segments.push_back(segment_trajectory);
            trial_segment_durations.push_back(segment_T);
            t_accum += segment_T;

            TimedJointTrajectoryPoint knot_point;
            knot_point.time_from_start_s = t_accum;
            knot_point.q_model = QModel(CopyStdToEigen(state_end.q));
            knot_point.dq_model = CopyStdToEigen(state_end.dq);
            knot_point.ddq_model = CopyStdToEigen(state_end.ddq);
            trial_points.push_back(knot_point);
            trial_knot_velocities[i] = knot_point.dq_model;
            trial_knot_accels[i] = knot_point.ddq_model;

            double seg_v_ratio = 0.0;
            double seg_a_ratio = 0.0;
            double seg_j_ratio = 0.0;
            std::vector<double> sample_q(mapper_.dof());
            std::vector<double> sample_dq(mapper_.dof());
            std::vector<double> sample_ddq(mapper_.dof());
            std::vector<double> sample_jerk(mapper_.dof());
            for (int sample = 0; sample <= kRuckigSamplesPerSegment; ++sample) {
                const double alpha = static_cast<double>(sample) / static_cast<double>(kRuckigSamplesPerSegment);
                const double t_sample = segment_T * alpha;
                std::size_t section = 0;
                segment_trajectory.at_time(t_sample, sample_q, sample_dq, sample_ddq, sample_jerk, section);
                for (int j = 0; j < mapper_.dof(); ++j) {
                    if (limits.v_max[j] > 0.0) {
                        seg_v_ratio = std::max(seg_v_ratio, std::abs(sample_dq[j]) / limits.v_max[j]);
                    }
                    if (limits.a_max[j] > 0.0) {
                        seg_a_ratio = std::max(seg_a_ratio, std::abs(sample_ddq[j]) / limits.a_max[j]);
                    }
                    if (limits.j_max[j] > 0.0) {
                        seg_j_ratio = std::max(seg_j_ratio, std::abs(sample_jerk[j]) / limits.j_max[j]);
                    }
                }
            }

            min_segment_duration = std::min(min_segment_duration, segment_T);
            max_segment_duration = std::max(max_segment_duration, segment_T);
            max_v_ratio = std::max(max_v_ratio, seg_v_ratio);
            max_a_ratio = std::max(max_a_ratio, seg_a_ratio);
            max_j_ratio = std::max(max_j_ratio, seg_j_ratio);

            const Eigen::VectorXd dv = trial_points[i].dq_model - trial_points[i - 1].dq_model;
            knot_velocity_continuity += dv.norm();
            current_q = knot_point.q_model.v;
            current_dq = knot_point.dq_model;
            current_ddq = knot_point.ddq_model;
        }

        if (!attempt_success || trial_points.size() != request.joint_path.q_knots.size()) {
            continue;
        }

        const double interior_stop_penalty =
            ComputeInteriorStopPenalty(request.joint_path.q_knots,
                                       trial_knot_velocities,
                                       trial_segment_durations);
        const double speed_floor_penalty =
            ComputeSpeedFloorPenalty(request.joint_path.q_knots,
                                     trial_knot_velocities,
                                     trial_segment_durations);
        double preferred_shape_error = 0.0;
        if (!request.preferred_segment_durations_s.empty()) {
            preferred_shape_error =
                ComputeNormalizedDurationMismatch(request.preferred_segment_durations_s,
                                                  trial_segment_durations);
        }
        const double velocity_flip_penalty =
            ComputeVelocityFlipPenalty(request.joint_path.q_knots,
                                       trial_knot_velocities,
                                       trial_segment_durations);
        const bool has_stop_violation =
            HasInteriorStopViolation(request.joint_path.q_knots,
                                     trial_knot_velocities,
                                     trial_segment_durations,
                                     continuity_stop_floor_ratio_ruckig);
        const double duration_roughness_penalty =
            ComputeDurationRoughnessPenalty(trial_segment_durations);
        if (use_two_pass_velocity_search && pass == 0 && has_stop_violation) {
            continue;
        }
        if (max_boundary_dq_jump > boundary_hard_dq_jump_max ||
            max_boundary_ddq_jump > boundary_hard_ddq_jump_max) {
            last_failure_reason =
                "Ruckig boundary continuity over hard limit. dq_jump=" +
                std::to_string(max_boundary_dq_jump) +
                " ddq_jump=" + std::to_string(max_boundary_ddq_jump);
            continue;
        }
        path_success = true;
        pass_success = true;
        const double continuity_penalty =
            8.0 * max_boundary_q_jump +
            2.0 * max_boundary_dq_jump +
            0.30 * max_boundary_ddq_jump;
        const double low_velocity_scale_penalty =
            std::max(0.0, continuity_min_knot_scale - velocity_scale);
        const double boundary_relax_penalty =
            static_cast<double>(boundary_relaxed_segments);
        const double update_diag_mean_calc_us =
            (update_diag_steps > 0) ? (update_diag_calc_us_sum / static_cast<double>(update_diag_steps)) : 0.0;
        const double soft_score =
            0.04 * t_accum +
            0.12 * knot_velocity_continuity +
            0.30 * max_a_ratio +
            0.20 * max_j_ratio +
            0.05 * max_v_ratio +
            0.08 * duration_roughness_penalty +
            0.45 * preferred_shape_error * std::max(1.0, t_accum) +
            0.0002 * update_diag_mean_calc_us +
            0.35 * boundary_relax_penalty +
            continuity_low_scale_weight_ruckig * low_velocity_scale_penalty;
        CandidateQualityRank rank;
        rank.stop_violation = has_stop_violation ? 1 : 0;
        rank.monotonic_zero_crossings = 0;
        rank.boundary_relaxed_segments = boundary_relaxed_segments;
        rank.monotonic_violation = 0.0;
        rank.velocity_flip_penalty = velocity_flip_penalty;
        rank.interior_stop_penalty = interior_stop_penalty;
        rank.speed_floor_penalty = speed_floor_penalty;
        rank.continuity_penalty = continuity_penalty;
        rank.soft_score = soft_score;
        rank.total_time = t_accum;
        rank.velocity_scale = velocity_scale;
        if (IsCandidateRankBetter(rank, best_rank)) {
            best_rank = rank;
            best_total_time = t_accum;
            best_segments = std::move(trial_segments);
            best_points = std::move(trial_points);
            best_segment_durations = std::move(trial_segment_durations);
            best_knot_velocities = std::move(trial_knot_velocities);
            best_knot_accels = std::move(trial_knot_accels);
            best_velocity_scale = velocity_scale;
            best_min_segment_duration = min_segment_duration;
            best_max_segment_duration = max_segment_duration;
            best_max_v_ratio = max_v_ratio;
            best_max_a_ratio = max_a_ratio;
            best_max_j_ratio = max_j_ratio;
            if (ruckig_update_diag_log) {
                std::cout << "[MoveLDiag][Time] ruckig_update_diag"
                          << " velocity_scale=" << velocity_scale
                          << " steps=" << update_diag_steps
                          << " new_calc=" << update_diag_new_calculations
                          << " calc_us_mean=" << update_diag_mean_calc_us
                          << " calc_us_max=" << update_diag_calc_us_max
                          << "\n";
            }
        }
        }
        if (budget_exceeded) {
            break;
        }
        if (pass_success) {
            break;
        }
    }

    if (!path_success) {
        out->report.fail_code = TimeParameterizationFailCode::NumericFailure;
        out->report.reason = budget_exceeded
                                 ? "Ruckig planning exceeded solve budget (" +
                                       std::to_string(solve_budget_s) + " s)."
                                 : last_failure_reason;
        if (error) {
            *error = out->report.reason;
        }
        return false;
    }

    for (std::size_t i = 1; i < best_segments.size(); ++i) {
        RuckigSampleState prev_end;
        RuckigSampleState curr_start;
        std::string sample_error;
        if (!SampleRuckigStateAt(best_segments[i - 1], mapper_.dof(), best_segments[i - 1].get_duration(), &prev_end, &sample_error) ||
            !SampleRuckigStateAt(best_segments[i], mapper_.dof(), 0.0, &curr_start, &sample_error)) {
            out->report.fail_code = TimeParameterizationFailCode::NumericFailure;
            out->report.reason = sample_error;
            if (error) *error = out->report.reason;
            return false;
        }
        const double q_jump = MaxAbsDiff(prev_end.q, curr_start.q);
        const double dq_jump = MaxAbsDiff(prev_end.dq, curr_start.dq);
        const double ddq_jump = MaxAbsDiff(prev_end.ddq, curr_start.ddq);
        if (q_jump > kBoundaryTolQ || dq_jump > kBoundaryTolDq || ddq_jump > kBoundaryTolDdq) {
            out->report.fail_code = TimeParameterizationFailCode::NumericFailure;
            out->report.reason =
                "Ruckig continuity check failed across segment boundary.";
            if (error) {
                *error = out->report.reason +
                    " q_jump=" + std::to_string(q_jump) +
                    " dq_jump=" + std::to_string(dq_jump) +
                    " ddq_jump=" + std::to_string(ddq_jump);
            }
            return false;
        }
    }

    if (!best_segments.empty()) {
        RuckigSampleState first_state;
        RuckigSampleState last_state;
        std::string sample_error;
        if (!SampleRuckigStateAt(best_segments.front(), mapper_.dof(), 0.0, &first_state, &sample_error) ||
            !SampleRuckigStateAt(best_segments.back(), mapper_.dof(), best_segments.back().get_duration(), &last_state, &sample_error)) {
            out->report.fail_code = TimeParameterizationFailCode::NumericFailure;
            out->report.reason = sample_error;
            if (error) *error = out->report.reason;
            return false;
        }
        if (!best_points.empty()) {
            best_points.front().q_model = QModel(CopyStdToEigen(first_state.q));
            best_points.front().dq_model = CopyStdToEigen(first_state.dq);
            best_points.front().ddq_model = CopyStdToEigen(first_state.ddq);
            best_points.back().q_model = QModel(CopyStdToEigen(last_state.q));
            best_points.back().dq_model = CopyStdToEigen(last_state.dq);
            best_points.back().ddq_model = CopyStdToEigen(last_state.ddq);
        }
    }

    out->trajectory.points = std::move(best_points);
    out->trajectory.ruckig_segments = std::move(best_segments);
    out->trajectory.total_time_s = best_total_time;
    out->report.min_segment_duration_s = best_min_segment_duration;
    out->report.max_segment_duration_s = best_max_segment_duration;
    out->report.max_v_ratio = best_max_v_ratio;
    out->report.max_a_ratio = best_max_a_ratio;
    out->report.max_j_ratio = best_max_j_ratio;
    out->debug_knot_q_model = out->trajectory.points.empty()
                                  ? std::vector<QModel>()
                                  : std::vector<QModel>(out->trajectory.points.size(), QModel());
    out->debug_knot_dq_model = best_knot_velocities;
    out->debug_knot_ddq_model = best_knot_accels;
    out->debug_segment_durations_s = best_segment_durations;
    out->debug_selected_velocity_scale = best_velocity_scale;
    for (std::size_t i = 0; i < out->trajectory.points.size(); ++i) {
        out->debug_knot_q_model[i] = out->trajectory.points[i].q_model;
    }
    out->report.total_time_s = best_total_time;
    out->report.num_output_points = static_cast<int>(out->trajectory.points.size());
    out->report.ok = true;
    out->report.fail_code = TimeParameterizationFailCode::None;
    out->report.reason = "ok";
    out->ok = true;
    return true;
}

bool TrajectoryTimeParameterizer::Parameterize(const TimeParameterizationRequest& request,
                                               TimeParameterizationResult* out,
                                               std::string* error) const {
    if (out == nullptr) {
        if (error) {
            *error = "Parameterize output pointer is null.";
        }
        return false;
    }
    *out = TimeParameterizationResult();

    std::string validate_error;
    if (!ValidateRequest(mapper_, request, &validate_error)) {
        out->report.fail_code = request.joint_path.q_knots.empty()
                                    ? TimeParameterizationFailCode::EmptyPath
                                    : TimeParameterizationFailCode::InvalidRequest;
        out->report.reason = validate_error;
        if (error) {
            *error = validate_error;
        }
        return false;
    }

    const JointLimits limits = mapper_.limits();
    if (limits.v_max.size() != mapper_.dof() || limits.a_max.size() != mapper_.dof() ||
        limits.j_max.size() != mapper_.dof()) {
        out->report.fail_code = TimeParameterizationFailCode::LimitUnavailable;
        out->report.reason = "Joint limit vector dimensions do not match mapper dof.";
        if (error) {
            *error = out->report.reason;
        }
        return false;
    }
    if (!limits.v_max.allFinite() || !limits.a_max.allFinite() || !limits.j_max.allFinite()) {
        out->report.fail_code = TimeParameterizationFailCode::LimitUnavailable;
        out->report.reason = "Joint limits contain non-finite values.";
        if (error) {
            *error = out->report.reason;
        }
        return false;
    }

    out->report.num_input_knots = static_cast<int>(request.joint_path.q_knots.size());

    bool ok = false;
    switch (request.cfg.backend) {
        case TimeParameterizationBackend::Quintic:
            ok = ParameterizeQuintic(request, limits, out, error);
            break;
        case TimeParameterizationBackend::Septic: {
            ok = ParameterizeSeptic(request, limits, out, error);
            if (!ok && request.joint_path.q_knots.size() > 2) {
                TimeParameterizationRequest fallback_request = request;
                fallback_request.cfg.backend = TimeParameterizationBackend::Ruckig;
                fallback_request.cfg.ruckig_enable_knot_velocity = true;
                ok = ParameterizeRuckig(fallback_request, limits, out, error);
            }
            break;
        }
        case TimeParameterizationBackend::Ruckig:
            ok = ParameterizeRuckig(request, limits, out, error);
            break;
        default:
            out->report.fail_code = TimeParameterizationFailCode::InvalidRequest;
            out->report.reason = "Unsupported time parameterization backend.";
            if (error) {
                *error = out->report.reason;
            }
            return false;
    }

    if (!ok) {
        return false;
    }

    std::string smooth_error;
    if (!ApplyUnifiedSmoothingOptimization(limits, out, &smooth_error)) {
        out->ok = false;
        out->report.ok = false;
        out->report.fail_code = TimeParameterizationFailCode::NumericFailure;
        out->report.reason =
            smooth_error.empty() ? "Unified smoothing optimization failed." : smooth_error;
        if (error) {
            *error = out->report.reason;
        }
        return false;
    }
    out->ok = true;
    out->report.ok = true;
    return true;
}

bool TrajectoryTimeParameterizer::EvaluateAt(const TimedJointTrajectory& trajectory,
                                             double time_s,
                                             TimedJointTrajectoryPoint* out,
                                             std::string* error) const {
    if (out == nullptr) {
        if (error) {
            *error = "EvaluateAt output pointer is null.";
        }
        return false;
    }
    if (trajectory.points.empty()) {
        if (error) {
            *error = "TimedJointTrajectory is empty.";
        }
        return false;
    }
    if (trajectory.points.size() == 1) {
        *out = trajectory.points.front();
        return true;
    }

    auto fill_from_ruckig_segment = [&](const ruckig::Trajectory<0>& segment_trajectory,
                                        double local_time_s,
                                        double output_time_s) -> bool {
        std::vector<double> q(mapper_.dof());
        std::vector<double> dq(mapper_.dof());
        std::vector<double> ddq(mapper_.dof());
        try {
            segment_trajectory.at_time(local_time_s, q, dq, ddq);
        } catch (const std::exception& ex) {
            if (error) {
                *error = std::string("Ruckig EvaluateAt failed: ") + ex.what();
            }
            return false;
        }
        out->time_from_start_s = output_time_s;
        out->q_model = QModel(CopyStdToEigen(q));
        out->dq_model = CopyStdToEigen(dq);
        out->ddq_model = CopyStdToEigen(ddq);
        return true;
    };

    if (trajectory.backend == TimeParameterizationBackend::Ruckig &&
        trajectory.ruckig_segments.size() + 1 != trajectory.points.size()) {
        if (error) {
            *error = "TimedJointTrajectory Ruckig segment count does not match points.";
        }
        return false;
    }

    if (time_s <= 0.0) {
        if (trajectory.backend == TimeParameterizationBackend::Ruckig && !trajectory.ruckig_segments.empty()) {
            return fill_from_ruckig_segment(trajectory.ruckig_segments.front(), 0.0, 0.0);
        }
        *out = trajectory.points.front();
        return true;
    }
    if (time_s >= trajectory.total_time_s) {
        if (trajectory.backend == TimeParameterizationBackend::Ruckig && !trajectory.ruckig_segments.empty()) {
            const ruckig::Trajectory<0>& last_segment = trajectory.ruckig_segments.back();
            return fill_from_ruckig_segment(last_segment, last_segment.get_duration(), trajectory.total_time_s);
        }
        *out = trajectory.points.back();
        return true;
    }

    std::size_t seg = 1;
    while (seg < trajectory.points.size() && trajectory.points[seg].time_from_start_s < time_s) {
        ++seg;
    }
    if (seg >= trajectory.points.size()) {
        *out = trajectory.points.back();
        return true;
    }

    const TimedJointTrajectoryPoint& p0 = trajectory.points[seg - 1];
    const TimedJointTrajectoryPoint& p1 = trajectory.points[seg];
    const double T = p1.time_from_start_s - p0.time_from_start_s;
    if (!(T > 0.0)) {
        if (error) {
            *error = "TimedJointTrajectory contains non-increasing knot times.";
        }
        return false;
    }

    if (trajectory.backend == TimeParameterizationBackend::Ruckig) {
        const ruckig::Trajectory<0>& segment_trajectory = trajectory.ruckig_segments[seg - 1];
        return fill_from_ruckig_segment(segment_trajectory, time_s - p0.time_from_start_s, time_s);
    }

    Eigen::VectorXd q;
    Eigen::VectorXd dq;
    Eigen::VectorXd ddq;
    std::string eval_error;
    const bool eval_ok =
        (trajectory.backend == TimeParameterizationBackend::Septic)
            ? EvaluateSepticSegment(p0.q_model.v,
                                    p1.q_model.v,
                                    p0.dq_model,
                                    p1.dq_model,
                                    p0.ddq_model,
                                    p1.ddq_model,
                                    T,
                                    time_s - p0.time_from_start_s,
                                    &q,
                                    &dq,
                                    &ddq,
                                    &eval_error)
            : EvaluateQuinticSegment(p0.q_model.v,
                                     p1.q_model.v,
                                     T,
                                     time_s - p0.time_from_start_s,
                                     &q,
                                     &dq,
                                     &ddq,
                                     &eval_error);
    if (!eval_ok) {
        if (error) {
            *error = eval_error;
        }
        return false;
    }

    out->time_from_start_s = time_s;
    out->q_model = QModel(q);
    out->dq_model = dq;
    out->ddq_model = ddq;
    return true;
}

TimeParameterizationResult TrajectoryTimeParameterizer::Parameterize(const TimeParameterizationRequest& request) const {
    TimeParameterizationResult out;
    std::string error;
    if (!Parameterize(request, &out, &error) && out.report.reason.empty()) {
        throw std::runtime_error(error);
    }
    return out;
}

}  // namespace robot
