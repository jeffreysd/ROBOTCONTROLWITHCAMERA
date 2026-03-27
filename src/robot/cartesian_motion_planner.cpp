#include "robot/cartesian_motion_planner.hpp"

#include <pinocchio/spatial/explog.hpp>

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstring>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace robot {

namespace {

bool MovelDiagLogEnabled() {
    const char* v = std::getenv("SIMDIAG_MOVEL_DIAG_LOG");
    if (!v || !*v) return false;
    return std::strcmp(v, "0") != 0 && std::strcmp(v, "false") != 0 && std::strcmp(v, "FALSE") != 0;
}

bool EnvFlagEnabled(const char* name, bool default_value) {
    const char* v = std::getenv(name);
    if (v == nullptr || v[0] == '\0') {
        return default_value;
    }
    return std::strcmp(v, "0") != 0 && std::strcmp(v, "false") != 0 && std::strcmp(v, "FALSE") != 0;
}

bool EnableLegacyPathConditioning() {
    return EnvFlagEnabled("SIMDIAG_CART_LEGACY_PATH_CONDITIONING", false);
}

bool EnablePreferredDurationsByDefault() {
    return EnvFlagEnabled("SIMDIAG_CART_ENABLE_PREFERRED_DURATIONS", false);
}

bool EnableTerminalShapingByDefault() {
    return EnvFlagEnabled("SIMDIAG_CART_TERMINAL_SHAPING_ENABLE", false);
}

double GetEnvDoubleOrDefault(const char* name, double default_value) {
    const char* raw = std::getenv(name);
    if (raw == nullptr || raw[0] == '\0') {
        return default_value;
    }
    try {
        return std::stod(std::string(raw));
    } catch (...) {
        return default_value;
    }
}

bool EnableContinuousPathRebuild() {
    // Keep sparse MoveL knots by default. The dense rebuilt path is useful only
    // for targeted diagnostics and otherwise hurts speed stability and solve time.
    if (EnvFlagEnabled("ROBOT_ENABLE_CONTINUOUS_PATH_REBUILD", false)) {
        return true;
    }
    return EnvFlagEnabled("SIMDIAG_ENABLE_CONTINUOUS_PATH_REBUILD", false);
}

double GetSolveBudgetSeconds() {
    const char* raw = std::getenv("SIMDIAG_CART_PLAN_BUDGET_S");
    if (raw == nullptr || raw[0] == '\0') {
        raw = std::getenv("SIMDIAG_TIME_SOLVE_BUDGET_S");
    }
    double budget_s = 3.0;
    if (raw != nullptr && raw[0] != '\0') {
        try {
            budget_s = std::stod(std::string(raw));
        } catch (...) {
            budget_s = 3.0;
        }
    }
    return std::max(0.30, std::min(30.0, budget_s));
}

bool IsSolveBudgetExceeded(const std::chrono::steady_clock::time_point& start_time,
                           double budget_s) {
    if (!(budget_s > 0.0)) {
        return false;
    }
    const double elapsed_s =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start_time).count();
    return elapsed_s >= budget_s;
}

double RemainingSolveBudgetMs(const std::chrono::steady_clock::time_point& start_time,
                              double budget_s) {
    if (!(budget_s > 0.0)) {
        return std::numeric_limits<double>::infinity();
    }
    const double elapsed_s =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start_time).count();
    return std::max(0.0, (budget_s - elapsed_s) * 1000.0);
}

enum class PreferredDurationProfile {
    SCurve,
    Trapezoid,
    CurveSmooth,
};

PreferredDurationProfile GetPreferredDurationProfile() {
    const char* raw = std::getenv("SIMDIAG_CART_PREFERRED_PROFILE");
    if (raw == nullptr || raw[0] == '\0') {
        raw = std::getenv("SIMDIAG_MOVEL_DURATION_PROFILE");
    }
    if (raw == nullptr || raw[0] == '\0') {
        return PreferredDurationProfile::CurveSmooth;
    }
    std::string profile(raw);
    std::transform(profile.begin(), profile.end(), profile.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    if (profile == "trapezoid" || profile == "trap") {
        return PreferredDurationProfile::Trapezoid;
    }
    if (profile == "curvesmooth" || profile == "curve_smooth" ||
        profile == "sin2" || profile == "sin2_acc") {
        return PreferredDurationProfile::CurveSmooth;
    }
    return PreferredDurationProfile::SCurve;
}

const char* PreferredDurationProfileName(PreferredDurationProfile profile) {
    switch (profile) {
        case PreferredDurationProfile::SCurve:
            return "scurve";
        case PreferredDurationProfile::Trapezoid:
            return "trapezoid";
        case PreferredDurationProfile::CurveSmooth:
            return "curvesmooth";
        default:
            return "unknown";
    }
}

double ClampScalar(double x, double lo, double hi) {
    return std::max(lo, std::min(hi, x));
}

struct UnifiedPathConditioningConfig {
    bool enable{false};
    bool smooth_all_axes{true};
    double data_weight{1.0};
    double smooth_weight{0.40};
    int iterations{8};
    double max_delta_rad{0.015};
    double base_smooth_weight{0.12};
    int base_iterations{4};
    double base_max_delta_rad{0.004};
    double osc_smooth_weight{0.40};
    int osc_iterations{10};
    double osc_max_delta_rad{0.015};
    int min_sign_flips{1};
    double min_tv_over_net{1.20};
    bool enforce_monotone{true};
    double monotone_min_abs_net_rad{2e-3};
    int monotone_min_sign_flips{2};
    double monotone_min_tv_over_net{1.45};
    double monotone_eps_rad{2e-4};
};

struct AxisPathOscMetrics {
    double abs_net{0.0};
    double total_variation{0.0};
    double tv_over_net{1.0};
    int sign_flips{0};
};

UnifiedPathConditioningConfig LoadUnifiedPathConditioningConfig() {
    UnifiedPathConditioningConfig cfg;
    cfg.enable = EnvFlagEnabled("SIMDIAG_CART_UNIFIED_PATH_CONDITIONING", false);
    cfg.smooth_all_axes =
        EnvFlagEnabled("SIMDIAG_CART_UNIFIED_PATH_SMOOTH_ALL_AXES", true);
    cfg.data_weight = std::max(1e-3, GetEnvDoubleOrDefault(
                                         "SIMDIAG_CART_UNIFIED_PATH_DATA_WEIGHT",
                                         cfg.data_weight));
    cfg.smooth_weight = std::max(1e-3, GetEnvDoubleOrDefault(
                                           "SIMDIAG_CART_UNIFIED_PATH_SMOOTH_WEIGHT",
                                           cfg.smooth_weight));
    cfg.iterations = std::clamp(static_cast<int>(std::lround(GetEnvDoubleOrDefault(
                                       "SIMDIAG_CART_UNIFIED_PATH_ITERATIONS",
                                       static_cast<double>(cfg.iterations)))),
                                1, 80);
    cfg.max_delta_rad = std::clamp(GetEnvDoubleOrDefault(
                                       "SIMDIAG_CART_UNIFIED_PATH_MAX_DELTA_RAD",
                                       cfg.max_delta_rad),
                                   1e-4, 0.30);
    cfg.base_smooth_weight = std::clamp(GetEnvDoubleOrDefault(
                                            "SIMDIAG_CART_UNIFIED_PATH_BASE_SMOOTH_WEIGHT",
                                            cfg.base_smooth_weight),
                                        1e-4, 10.0);
    cfg.base_iterations = std::clamp(static_cast<int>(std::lround(GetEnvDoubleOrDefault(
                                         "SIMDIAG_CART_UNIFIED_PATH_BASE_ITERATIONS",
                                         static_cast<double>(cfg.base_iterations)))),
                                     1, 80);
    cfg.base_max_delta_rad = std::clamp(GetEnvDoubleOrDefault(
                                            "SIMDIAG_CART_UNIFIED_PATH_BASE_MAX_DELTA_RAD",
                                            cfg.base_max_delta_rad),
                                        1e-5, 0.30);
    cfg.osc_smooth_weight = std::clamp(GetEnvDoubleOrDefault(
                                           "SIMDIAG_CART_UNIFIED_PATH_OSC_SMOOTH_WEIGHT",
                                           cfg.osc_smooth_weight),
                                       1e-4, 10.0);
    cfg.osc_iterations = std::clamp(static_cast<int>(std::lround(GetEnvDoubleOrDefault(
                                        "SIMDIAG_CART_UNIFIED_PATH_OSC_ITERATIONS",
                                        static_cast<double>(cfg.osc_iterations)))),
                                    1, 120);
    cfg.osc_max_delta_rad = std::clamp(GetEnvDoubleOrDefault(
                                           "SIMDIAG_CART_UNIFIED_PATH_OSC_MAX_DELTA_RAD",
                                           cfg.osc_max_delta_rad),
                                       1e-5, 0.30);
    cfg.min_sign_flips =
        std::clamp(static_cast<int>(std::lround(GetEnvDoubleOrDefault(
                       "SIMDIAG_CART_UNIFIED_PATH_MIN_SIGN_FLIPS",
                       static_cast<double>(cfg.min_sign_flips)))),
                   0, 50);
    cfg.min_tv_over_net = std::clamp(GetEnvDoubleOrDefault(
                                         "SIMDIAG_CART_UNIFIED_PATH_MIN_TV_OVER_NET",
                                         cfg.min_tv_over_net),
                                     1.0, 50.0);
    cfg.enforce_monotone = EnvFlagEnabled(
        "SIMDIAG_CART_UNIFIED_PATH_MONOTONE_ENFORCE", cfg.enforce_monotone);
    cfg.monotone_min_abs_net_rad = std::clamp(GetEnvDoubleOrDefault(
                                                  "SIMDIAG_CART_UNIFIED_PATH_MONOTONE_MIN_ABS_NET_RAD",
                                                  cfg.monotone_min_abs_net_rad),
                                              1e-6, 1.0);
    cfg.monotone_min_sign_flips =
        std::clamp(static_cast<int>(std::lround(GetEnvDoubleOrDefault(
                       "SIMDIAG_CART_UNIFIED_PATH_MONOTONE_MIN_SIGN_FLIPS",
                       static_cast<double>(cfg.monotone_min_sign_flips)))),
                   0, 50);
    cfg.monotone_min_tv_over_net = std::clamp(GetEnvDoubleOrDefault(
                                                  "SIMDIAG_CART_UNIFIED_PATH_MONOTONE_MIN_TV_OVER_NET",
                                                  cfg.monotone_min_tv_over_net),
                                              1.0, 100.0);
    cfg.monotone_eps_rad = std::clamp(GetEnvDoubleOrDefault(
                                          "SIMDIAG_CART_UNIFIED_PATH_MONOTONE_EPS_RAD",
                                          cfg.monotone_eps_rad),
                                      0.0, 0.02);
    return cfg;
}

AxisPathOscMetrics ComputeAxisPathOscMetrics(const JointPath& path,
                                             int axis,
                                             double step_eps_rad) {
    AxisPathOscMetrics m;
    if (path.q_knots.size() < 2 || axis < 0 || axis >= path.q_knots.front().size()) {
        return m;
    }
    const int knot_count = static_cast<int>(path.q_knots.size());
    const double start = path.q_knots.front().v[axis];
    const double end = path.q_knots.back().v[axis];
    m.abs_net = std::abs(end - start);
    double prev_step = path.q_knots[1].v[axis] - path.q_knots[0].v[axis];
    m.total_variation += std::abs(prev_step);
    for (int i = 2; i < knot_count; ++i) {
        const double step = path.q_knots[i].v[axis] - path.q_knots[i - 1].v[axis];
        m.total_variation += std::abs(step);
        if (std::abs(prev_step) > step_eps_rad &&
            std::abs(step) > step_eps_rad &&
            prev_step * step < 0.0) {
            ++m.sign_flips;
        }
        prev_step = step;
    }
    m.tv_over_net = m.total_variation / std::max(1e-9, m.abs_net);
    return m;
}

void SmoothAxisSequenceL2(const std::vector<double>& reference,
                          double data_weight,
                          double smooth_weight,
                          int iterations,
                          double max_delta,
                          std::vector<double>* output) {
    if (output == nullptr || reference.size() < 3) {
        return;
    }
    std::vector<double> x = reference;
    const std::size_t n = x.size();
    const double denom = std::max(1e-9, data_weight + 2.0 * smooth_weight);
    for (int iter = 0; iter < iterations; ++iter) {
        std::vector<double> next = x;
        for (std::size_t i = 1; i + 1 < n; ++i) {
            next[i] = (data_weight * reference[i] +
                       smooth_weight * (x[i - 1] + x[i + 1])) / denom;
        }
        next.front() = reference.front();
        next.back() = reference.back();
        x.swap(next);
    }

    if (max_delta > 0.0 && std::isfinite(max_delta)) {
        for (std::size_t i = 1; i + 1 < n; ++i) {
            x[i] = ClampScalar(x[i], reference[i] - max_delta, reference[i] + max_delta);
        }
    }
    x.front() = reference.front();
    x.back() = reference.back();
    *output = std::move(x);
}

void ProjectSequenceMonotone(double sign,
                             double eps_rad,
                             std::vector<double>* values) {
    if (values == nullptr || values->size() < 3) {
        return;
    }
    const std::size_t n = values->size();
    if (!(std::abs(sign) > 1e-9)) {
        return;
    }
    if (sign > 0.0) {
        for (std::size_t i = 1; i + 1 < n; ++i) {
            (*values)[i] = std::max((*values)[i], (*values)[i - 1] - eps_rad);
        }
        for (std::size_t i = n - 2; i >= 1; --i) {
            (*values)[i] = std::min((*values)[i], (*values)[i + 1] + eps_rad);
            if (i == 1) {
                break;
            }
        }
    } else {
        for (std::size_t i = 1; i + 1 < n; ++i) {
            (*values)[i] = std::min((*values)[i], (*values)[i - 1] + eps_rad);
        }
        for (std::size_t i = n - 2; i >= 1; --i) {
            (*values)[i] = std::max((*values)[i], (*values)[i + 1] - eps_rad);
            if (i == 1) {
                break;
            }
        }
    }
}

bool ApplyUnifiedJointPathConditioning(JointPath* path,
                                       const UnifiedPathConditioningConfig& cfg) {
    if (path == nullptr || path->q_knots.size() < 3 || !cfg.enable) {
        return false;
    }
    const int dof = path->q_knots.front().size();
    const std::size_t knot_count = path->q_knots.size();
    bool modified = false;
    for (int j = 0; j < dof; ++j) {
        const AxisPathOscMetrics m = ComputeAxisPathOscMetrics(*path, j, 1e-9);
        const bool oscillatory_axis =
            (m.sign_flips >= cfg.min_sign_flips) ||
            (m.tv_over_net >= cfg.min_tv_over_net);
        const bool needs_smoothing = cfg.smooth_all_axes || oscillatory_axis;
        if (!needs_smoothing) {
            continue;
        }

        std::vector<double> ref(knot_count, 0.0);
        for (std::size_t i = 0; i < knot_count; ++i) {
            ref[i] = path->q_knots[i].v[j];
        }
        std::vector<double> smoothed = ref;

        const double data_weight = cfg.data_weight;
        double smooth_weight = cfg.base_smooth_weight;
        int iterations = cfg.base_iterations;
        double max_delta = std::max(cfg.base_max_delta_rad, 0.04 * m.abs_net);
        if (oscillatory_axis) {
            smooth_weight = std::max(smooth_weight, cfg.osc_smooth_weight);
            iterations = std::max(iterations, cfg.osc_iterations);
            max_delta = std::max(max_delta, std::max(cfg.osc_max_delta_rad, 0.10 * m.abs_net));
        }
        if (std::isfinite(m.tv_over_net) && m.tv_over_net > 2.0) {
            const double gain = std::clamp(1.0 + 0.12 * (m.tv_over_net - 2.0), 1.0, 2.0);
            max_delta *= gain;
        }
        max_delta = std::clamp(max_delta, 1e-5, cfg.max_delta_rad);

        SmoothAxisSequenceL2(ref,
                             data_weight,
                             smooth_weight,
                             iterations,
                             max_delta,
                             &smoothed);

        if (cfg.enforce_monotone &&
            m.abs_net >= cfg.monotone_min_abs_net_rad &&
            ((m.sign_flips >= cfg.monotone_min_sign_flips &&
              m.tv_over_net >= cfg.monotone_min_tv_over_net) ||
             (cfg.smooth_all_axes && m.tv_over_net >= (cfg.monotone_min_tv_over_net + 0.25)))) {
            const double net_motion = ref.back() - ref.front();
            if (std::abs(net_motion) > 1e-9) {
                ProjectSequenceMonotone(net_motion, cfg.monotone_eps_rad, &smoothed);
            }
        }

        for (std::size_t i = 1; i + 1 < knot_count; ++i) {
            if (path->q_knots[i].v[j] != smoothed[i]) {
                path->q_knots[i].v[j] = smoothed[i];
                modified = true;
            }
        }
    }
    return modified;
}

constexpr double kSCurveMaxVel = 2.1875;
constexpr double kSCurveMaxAcc = 7.513188404391613;

double EvaluateSCurveNormalizedDistance(double u) {
    const double x = ClampScalar(u, 0.0, 1.0);
    const double x2 = x * x;
    const double x3 = x2 * x;
    const double x4 = x3 * x;
    const double x5 = x4 * x;
    const double x6 = x5 * x;
    const double x7 = x6 * x;
    return 35.0 * x4 - 84.0 * x5 + 70.0 * x6 - 20.0 * x7;
}

double InvertSCurveNormalizedDistance(double s) {
    const double target = ClampScalar(s, 0.0, 1.0);
    double lo = 0.0;
    double hi = 1.0;
    for (int iter = 0; iter < 64; ++iter) {
        const double mid = 0.5 * (lo + hi);
        if (EvaluateSCurveNormalizedDistance(mid) < target) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    return 0.5 * (lo + hi);
}

double ComputeSCurveDuration(double distance_m, double v_limit_m_s, double a_limit_m_s2) {
    if (!(distance_m > 1e-9) || !(v_limit_m_s > 1e-9) || !(a_limit_m_s2 > 1e-9)) {
        return 0.0;
    }
    double total_time = 0.0;
    total_time = std::max(total_time, kSCurveMaxVel * distance_m / v_limit_m_s);
    total_time = std::max(total_time, std::sqrt(kSCurveMaxAcc * distance_m / a_limit_m_s2));
    return total_time;
}

struct CurveSmoothSin2Param {
    double J{0.0};
    double T1{0.0};
    double T2{0.0};
    double t1{0.0};
    double t2{0.0};
    double t3{0.0};
    double t4{0.0};
    double Js{0.0};
    double Je{0.0};
    double vs{0.0};
    double ve{0.0};
    double ae{0.0};
    double Ae_return{0.0};
    double As_return{0.0};
    int disCase{0};
    bool valid{false};
};

inline double Sq(double x) { return x * x; }

double CurveSmoothDisplacementCaseOne(const CurveSmoothSin2Param& p, double t) {
    const double pi = M_PI;
    const double t_total = p.t1 + p.t2 + p.t3 + p.t4;
    const double tc = ClampScalar(t, 0.0, std::max(0.0, t_total));
    const double t1 = p.t1;
    const double t2 = p.t2;
    const double t3 = p.t3;
    const double T1 = p.T1;
    const double ae = p.ae;
    const double vs = p.vs;
    const double J = p.J;
    const double Js = p.Js;
    const double Je = p.Je;
    const double Ae = p.Ae_return;
    const double As = p.As_return;
    const int dis_case = p.disCase;

    const double v1 = vs + (Sq(Ae) - Sq(As)) * pi / (4.0 * J);
    const double v2 = v1 + Ae * T1;
    const double s1 = (vs * pi * (Ae - As) / (2.0 * J)) +
                      Sq(pi) * As * Sq(Ae - As) / (8.0 * Sq(J)) +
                      std::pow(Ae - As, 3) * (Sq(pi) / 4.0 - 1.0) / (4.0 * Sq(J));
    const double s2 = s1 + v1 * T1 + Sq(T1) * Ae / 2.0;
    const double s3 = s2 + pi * v2 * Ae / (2.0 * J) +
                      std::pow(Ae, 3) * (Sq(pi) / 4.0 + 1.0) / (4.0 * Sq(J));

    if (tc <= t1) {
        if (dis_case == 14) {
            return (As + ae) * Sq(tc) / 4.0 -
                   (ae - As) * Sq(std::sin(Js * tc)) / (4.0 * Sq(Js)) + vs * tc;
        }
        return (As + Ae) * Sq(tc) / 4.0 -
               (Ae - As) * Sq(std::sin(Js * tc)) / (4.0 * Sq(Js)) + vs * tc;
    }
    if (tc <= t1 + t2) {
        const double tt = tc - t1;
        return s1 + v1 * tt + Ae * Sq(tt) / 2.0;
    }
    if (tc <= t1 + t2 + t3) {
        const double tt = tc - t1 - T1;
        if (dis_case == 12) {
            return s2 + v2 * tt + (Ae - ae) * Sq(tt) / 4.0 +
                   (Ae - ae) * Sq(std::sin(Je * tt)) / (4.0 * Sq(Je)) +
                   ae * Sq(tt) / 2.0;
        }
        return s2 + v2 * tt + Ae * Sq(tt) / 4.0 +
               Ae * Sq(std::sin(Je * tt)) / (4.0 * Sq(Je));
    }
    const double tt = tc - t1 - T1 - t3;
    return s3 + (v2 + pi * Sq(Ae) / (4.0 * J)) * tt;
}

CurveSmoothSin2Param BuildCurveSmoothCaseFour(double Ve,
                                              double Ae,
                                              double Vs,
                                              double As,
                                              double J,
                                              double L) {
    CurveSmoothSin2Param out;
    const double pi = M_PI;
    double Ae_low = std::max(1e-6, std::max(std::abs(As), 1e-6));
    double Ae_high = std::max(Ae, Ae_low * 10.0);
    auto s_total_no_cruise = [&](double Ae_try) -> double {
        double T1 = (Ve - Vs) / Ae_try - pi * (2.0 * Ae_try - Sq(As) / Ae_try) / (4.0 * J);
        if (T1 < 0.0) T1 = 0.0;
        const double V1 = Vs + (Sq(Ae_try) - Sq(As)) * pi / (4.0 * J);
        const double V2 = V1 + Ae_try * T1;
        const double S1 = (Vs * pi * (Ae_try - As) / (2.0 * J)) +
                          Sq(pi) * As * Sq(Ae_try - As) / (8.0 * Sq(J)) +
                          std::pow(Ae_try - As, 3) * (Sq(pi) / 4.0 - 1.0) / (4.0 * Sq(J));
        const double S2 = S1 + V1 * T1 + Sq(T1) * Ae_try / 2.0;
        const double S3 = S2 + pi * V2 * Ae_try / (2.0 * J) +
                          std::pow(Ae_try, 3) * (Sq(pi) / 4.0 + 1.0) / (4.0 * Sq(J));
        return S3;
    };

    int guard = 0;
    while (s_total_no_cruise(Ae_high) < L && guard++ < 40) {
        Ae_high *= 2.0;
    }
    for (int it = 0; it < 80; ++it) {
        const double mid = 0.5 * (Ae_low + Ae_high);
        if (s_total_no_cruise(mid) >= L) Ae_high = mid;
        else Ae_low = mid;
    }
    const double Ae_sol = Ae_high;

    double T1 = (Ve - Vs) / Ae_sol - pi * (2.0 * Ae_sol - Sq(As) / Ae_sol) / (4.0 * J);
    if (T1 < 0.0) T1 = 0.0;

    const double V1 = Vs + (Sq(Ae_sol) - Sq(As)) * pi / (4.0 * J);
    const double V2 = V1 + Ae_sol * T1;
    const double V3 = V2 + pi * Sq(Ae_sol) / (4.0 * J);

    const double S1 = (Vs * pi * (Ae_sol - As) / (2.0 * J)) +
                      Sq(pi) * As * Sq(Ae_sol - As) / (8.0 * Sq(J)) +
                      std::pow(Ae_sol - As, 3) * (Sq(pi) / 4.0 - 1.0) / (4.0 * Sq(J));
    const double S2 = S1 + V1 * T1 + Sq(T1) * Ae_sol / 2.0;
    const double S3 = S2 + pi * V2 * Ae_sol / (2.0 * J) +
                      std::pow(Ae_sol, 3) * (Sq(pi) / 4.0 + 1.0) / (4.0 * Sq(J));
    const double T2 = (V3 > 1e-12) ? std::max(0.0, (L - S3) / V3) : 0.0;

    out.J = J;
    out.T1 = T1;
    out.T2 = T2;
    out.t1 = pi * (Ae_sol - As) / (2.0 * J);
    out.t2 = T1;
    out.t3 = pi * Ae_sol / (2.0 * J);
    out.t4 = T2;
    out.Js = (Ae_sol - As != 0.0) ? (J / (Ae_sol - As)) : 0.0;
    out.Je = (Ae_sol != 0.0) ? (J / Ae_sol) : 0.0;
    out.vs = Vs;
    out.ve = Ve;
    out.ae = 0.0;
    out.Ae_return = Ae_sol;
    out.As_return = As;
    out.disCase = 4;
    out.valid = std::isfinite(out.t1) && std::isfinite(out.t2) && std::isfinite(out.t3) &&
                std::isfinite(out.t4) && (out.t1 >= 0.0) && (out.t2 >= 0.0) &&
                (out.t3 >= 0.0) && (out.t4 >= 0.0);
    return out;
}

CurveSmoothSin2Param BuildCurveSmoothCaseOne(double Ve,
                                             double Ae,
                                             double Vs,
                                             double As,
                                             double J,
                                             double L) {
    CurveSmoothSin2Param out;
    const double pi = M_PI;
    double T1 = (Ve - Vs) / Ae - pi * (2.0 * Ae - Sq(As) / Ae) / (4.0 * J);
    if (T1 < 0.0) {
        T1 = 0.0;
        Ae = std::sqrt(2.0 * J * (Ve - Vs) / pi + Sq(As) / 2.0);
    }

    const double V1 = Vs + (Sq(Ae) - Sq(As)) * pi / (4.0 * J);
    const double V2 = V1 + Ae * T1;
    const double V3 = V2 + pi * Sq(Ae) / (4.0 * J);
    const double S1 = (Vs * pi * (Ae - As) / (2.0 * J)) +
                      Sq(pi) * As * Sq(Ae - As) / (8.0 * Sq(J)) +
                      std::pow(Ae - As, 3) * (Sq(pi) / 4.0 - 1.0) / (4.0 * Sq(J));
    const double S2 = S1 + V1 * T1 + Sq(T1) * Ae / 2.0;
    const double S3 = S2 + pi * V2 * Ae / (2.0 * J) +
                      std::pow(Ae, 3) * (Sq(pi) / 4.0 + 1.0) / (4.0 * Sq(J));
    const double T2 = (V3 > 1e-12) ? (L - S3) / V3 : -1.0;
    if (T2 < 0.0) {
        return BuildCurveSmoothCaseFour(Ve, Ae, Vs, As, J, L);
    }

    out.J = J;
    out.T1 = T1;
    out.T2 = T2;
    out.t1 = pi * (Ae - As) / (2.0 * J);
    out.t2 = T1;
    out.t3 = pi * Ae / (2.0 * J);
    out.t4 = T2;
    out.Js = (Ae - As != 0.0) ? (J / (Ae - As)) : 0.0;
    out.Je = (Ae != 0.0) ? (J / Ae) : 0.0;
    out.vs = Vs;
    out.ve = Ve;
    out.ae = 0.0;
    out.Ae_return = Ae;
    out.As_return = As;
    out.disCase = 1;
    out.valid = std::isfinite(out.t1) && std::isfinite(out.t2) && std::isfinite(out.t3) &&
                std::isfinite(out.t4) && (out.t1 >= 0.0) && (out.t2 >= 0.0) &&
                (out.t3 >= 0.0) && (out.t4 >= 0.0);
    return out;
}

CurveSmoothSin2Param BuildCurveSmoothPreferredParam(double distance_m,
                                                    double v_limit_m_s,
                                                    double a_limit_m_s2) {
    CurveSmoothSin2Param out;
    if (!(distance_m > 1e-9) || !(v_limit_m_s > 1e-9) || !(a_limit_m_s2 > 1e-9)) {
        return out;
    }
    // Keep jerk phase around ~35% of acceleration ramp; this ports curvesmooth Sin2 behavior
    // into the current preferred-duration generator without changing the main solver.
    constexpr double kJerkPhaseRatio = 0.35;
    const double jerk = std::max(1e-6,
                                 M_PI * a_limit_m_s2 * a_limit_m_s2 /
                                     (2.0 * kJerkPhaseRatio * std::max(1e-6, v_limit_m_s)));
    out = BuildCurveSmoothCaseOne(v_limit_m_s, a_limit_m_s2, 0.0, 0.0, jerk, distance_m);
    if (!out.valid) {
        return CurveSmoothSin2Param{};
    }
    const double total_t = out.t1 + out.t2 + out.t3 + out.t4;
    if (!(total_t > 0.0) || !std::isfinite(total_t)) {
        return CurveSmoothSin2Param{};
    }
    const double s_end = CurveSmoothDisplacementCaseOne(out, total_t);
    if (!std::isfinite(s_end) || s_end <= 0.0) {
        return CurveSmoothSin2Param{};
    }
    out.valid = true;
    return out;
}

double ComputeCurveSmoothDuration(double distance_m, double v_limit_m_s, double a_limit_m_s2) {
    const CurveSmoothSin2Param p = BuildCurveSmoothPreferredParam(distance_m, v_limit_m_s, a_limit_m_s2);
    if (!p.valid) {
        return 0.0;
    }
    return p.t1 + p.t2 + p.t3 + p.t4;
}

double InvertSCurveDistance(double distance_m,
                            double total_distance_m,
                            double v_limit_m_s,
                            double a_limit_m_s2) {
    if (!(total_distance_m > 1e-9)) {
        return 0.0;
    }
    const double total_time = ComputeSCurveDuration(total_distance_m, v_limit_m_s, a_limit_m_s2);
    if (!(total_time > 0.0) || !std::isfinite(total_time)) {
        return 0.0;
    }
    const double normalized_distance = ClampScalar(distance_m / total_distance_m, 0.0, 1.0);
    return total_time * InvertSCurveNormalizedDistance(normalized_distance);
}

double InvertCurveSmoothDistance(double distance_m,
                                 double total_distance_m,
                                 double v_limit_m_s,
                                 double a_limit_m_s2) {
    if (!(total_distance_m > 1e-9)) {
        return 0.0;
    }
    const CurveSmoothSin2Param p = BuildCurveSmoothPreferredParam(total_distance_m,
                                                                   v_limit_m_s,
                                                                   a_limit_m_s2);
    if (!p.valid) {
        return InvertSCurveDistance(distance_m, total_distance_m, v_limit_m_s, a_limit_m_s2);
    }
    const double target = ClampScalar(distance_m, 0.0, total_distance_m);
    const double total_t = p.t1 + p.t2 + p.t3 + p.t4;
    if (!(total_t > 0.0) || !std::isfinite(total_t)) {
        return InvertSCurveDistance(distance_m, total_distance_m, v_limit_m_s, a_limit_m_s2);
    }

    double lo = 0.0;
    double hi = total_t;
    for (int iter = 0; iter < 80; ++iter) {
        const double mid = 0.5 * (lo + hi);
        const double s_mid = ClampScalar(CurveSmoothDisplacementCaseOne(p, mid), 0.0, total_distance_m);
        if (s_mid < target) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    return 0.5 * (lo + hi);
}

CartesianLinePlannerConfig MakeRobustLineRecoveryConfig(const CartesianLinePlannerConfig& base,
                                                        double remaining_budget_ms) {
    CartesianLinePlannerConfig cfg = base;
    cfg.mode = CartesianLineTaskMode::PositionHardFinalPoseClosure;
    // Recovery pass should prioritize solvability over ultra-dense geometric sampling.
    cfg.interpolation.max_step_pos_m = std::max(cfg.interpolation.max_step_pos_m, 0.004);
    cfg.interpolation.max_step_rot_rad = std::max(cfg.interpolation.max_step_rot_rad, 0.04);
    cfg.interpolation.min_segments = std::max(cfg.interpolation.min_segments, 2);
    cfg.enable_recursive_subdivision = true;
    cfg.max_subdivide_depth = std::max(cfg.max_subdivide_depth, 8);
    cfg.max_seed_candidates = std::max(cfg.max_seed_candidates, 24);
    cfg.seed_perturbation_rad = std::max(cfg.seed_perturbation_rad, 0.18);
    cfg.max_planning_time_ms = std::max(cfg.max_planning_time_ms, 2600.0);
    if (std::isfinite(remaining_budget_ms) && remaining_budget_ms > 0.0) {
        cfg.max_planning_time_ms = std::min(cfg.max_planning_time_ms,
                                            std::max(150.0, remaining_budget_ms));
    }
    cfg.ik.max_iters = std::max(cfg.ik.max_iters, 560);
    cfg.ik.max_line_search_steps = std::max(cfg.ik.max_line_search_steps, 14);
    cfg.ik.max_step_norm = std::min(cfg.ik.max_step_norm, 0.12);
    cfg.ik.gain = std::min(cfg.ik.gain, 0.30);
    cfg.ik.lambda_min = std::max(cfg.ik.lambda_min, 1e-5);
    cfg.ik.lambda_max = std::max(cfg.ik.lambda_max, 0.20);
    cfg.ik.allow_soft_success = true;
    return cfg;
}

double ComputeTrapezoidDuration(double distance_m, double v_limit_m_s, double a_limit_m_s2) {
    if (!(distance_m > 1e-9) || !(v_limit_m_s > 1e-9) || !(a_limit_m_s2 > 1e-9)) {
        return 0.0;
    }
    const double t_acc = v_limit_m_s / a_limit_m_s2;
    const double d_acc = 0.5 * a_limit_m_s2 * t_acc * t_acc;
    if (2.0 * d_acc >= distance_m) {
        return 2.0 * std::sqrt(distance_m / a_limit_m_s2);
    }
    return 2.0 * t_acc + (distance_m - 2.0 * d_acc) / v_limit_m_s;
}

double ComputeCruiseBiasedDuration(double distance_m,
                                   double v_limit_m_s,
                                   double a_limit_m_s2,
                                   double accel_distance_ratio) {
    if (!(distance_m > 1e-9) || !(v_limit_m_s > 1e-9) || !(a_limit_m_s2 > 1e-9)) {
        return 0.0;
    }
    const double ratio = ClampScalar(accel_distance_ratio, 0.10, 0.49);
    const double accel_distance = ratio * distance_m;
    const double cruise_distance = std::max(0.0, distance_m - 2.0 * accel_distance);
    const double t_acc = std::sqrt(2.0 * accel_distance / a_limit_m_s2);
    const double v_peak = a_limit_m_s2 * t_acc;
    if (!(v_peak > 1e-9)) {
        return 0.0;
    }
    return 2.0 * t_acc + cruise_distance / std::min(v_limit_m_s, v_peak);
}

double InvertTrapezoidDistance(double distance_m,
                               double total_distance_m,
                               double v_limit_m_s,
                               double a_limit_m_s2) {
    if (!(total_distance_m > 1e-9) || !(v_limit_m_s > 1e-9) || !(a_limit_m_s2 > 1e-9)) {
        return 0.0;
    }
    const double clamped_d = std::max(0.0, std::min(total_distance_m, distance_m));
    const double t_acc = v_limit_m_s / a_limit_m_s2;
    const double d_acc = 0.5 * a_limit_m_s2 * t_acc * t_acc;
    if (2.0 * d_acc >= total_distance_m) {
        const double t_peak = std::sqrt(total_distance_m / a_limit_m_s2);
        if (clamped_d <= 0.5 * total_distance_m) {
            return std::sqrt(2.0 * clamped_d / a_limit_m_s2);
        }
        return 2.0 * t_peak - std::sqrt(2.0 * (total_distance_m - clamped_d) / a_limit_m_s2);
    }

    const double total_time = 2.0 * t_acc + (total_distance_m - 2.0 * d_acc) / v_limit_m_s;
    if (clamped_d <= d_acc) {
        return std::sqrt(2.0 * clamped_d / a_limit_m_s2);
    }
    if (clamped_d >= total_distance_m - d_acc) {
        return total_time - std::sqrt(2.0 * (total_distance_m - clamped_d) / a_limit_m_s2);
    }
    return t_acc + (clamped_d - d_acc) / v_limit_m_s;
}

double InvertCruiseBiasedDistance(double distance_m,
                                  double total_distance_m,
                                  double v_limit_m_s,
                                  double a_limit_m_s2,
                                  double accel_distance_ratio) {
    if (!(total_distance_m > 1e-9) || !(v_limit_m_s > 1e-9) || !(a_limit_m_s2 > 1e-9)) {
        return 0.0;
    }
    const double ratio = ClampScalar(accel_distance_ratio, 0.10, 0.49);
    const double d = std::max(0.0, std::min(total_distance_m, distance_m));
    const double d_acc = ratio * total_distance_m;
    const double t_acc = std::sqrt(2.0 * d_acc / a_limit_m_s2);
    const double v_peak = std::min(v_limit_m_s, a_limit_m_s2 * t_acc);
    const double d_acc_actual = 0.5 * v_peak * t_acc;
    const double d_cruise_start = d_acc_actual;
    const double d_cruise_end = std::max(d_cruise_start, total_distance_m - d_acc_actual);
    const double t_cruise = (d_cruise_end - d_cruise_start) / std::max(1e-9, v_peak);

    if (d <= d_cruise_start) {
        return std::sqrt(2.0 * d / a_limit_m_s2);
    }
    if (d >= d_cruise_end) {
        const double d_rem = total_distance_m - d;
        return 2.0 * t_acc + t_cruise - std::sqrt(2.0 * d_rem / a_limit_m_s2);
    }
    return t_acc + (d - d_cruise_start) / std::max(1e-9, v_peak);
}

bool IsOrientationDominantShortMoveL(double path_pos_m, double path_rot_rad) {
    return path_pos_m > 1e-9 &&
           path_pos_m <= 0.02 &&
           path_rot_rad >= 0.02 &&
           (path_rot_rad / path_pos_m) >= 1.5;
}

void RebalanceHeavyTerminalSegment(JointPath* path, double path_pos_m, double path_rot_rad) {
    if (path == nullptr || path->q_knots.size() < 4) {
        return;
    }
    if (!(path_pos_m > 1e-9) || path_pos_m > 0.08) {
        return;
    }
    if (IsOrientationDominantShortMoveL(path_pos_m, path_rot_rad)) {
        return;
    }

    const std::size_t n = path->q_knots.size();
    const Eigen::VectorXd& q_prev2 = path->q_knots[n - 3].v;
    Eigen::VectorXd& q_prev1 = path->q_knots[n - 2].v;
    const Eigen::VectorXd& q_last = path->q_knots[n - 1].v;

    const int j_begin = std::max<int>(0, static_cast<int>(q_last.size()) - 3);
    for (int j = j_begin; j < q_last.size(); ++j) {
        const double d1 = q_prev1[j] - q_prev2[j];
        const double d2 = q_last[j] - q_prev1[j];
        if (std::abs(d1) < 1e-5 || std::abs(d2) < 1e-5) {
            continue;
        }
        if (d1 * d2 <= 0.0) {
            continue;
        }

        const double total = q_last[j] - q_prev2[j];
        const double abs_total = std::abs(total);
        if (abs_total < 0.01) {
            continue;
        }

        const double last_share = std::abs(d2) / std::max(1e-9, std::abs(d1) + std::abs(d2));
        if (last_share < 0.62) {
            continue;
        }

        const double target_last_share = 0.42;
        const double target_q_prev1 = q_last[j] - target_last_share * total;
        const double lo = std::min(q_prev2[j], q_last[j]);
        const double hi = std::max(q_prev2[j], q_last[j]);
        q_prev1[j] = ClampScalar(target_q_prev1, lo, hi);
    }
}

void RedistributeDelayedTailActivation(JointPath* path, double path_pos_m, double path_rot_rad) {
    if (path == nullptr || path->q_knots.size() < 5) {
        return;
    }
    if (!(path_pos_m > 1e-9) || path_pos_m > 0.14) {
        return;
    }
    if (IsOrientationDominantShortMoveL(path_pos_m, path_rot_rad)) {
        return;
    }

    const std::size_t n = path->q_knots.size();
    const int dof = path->q_knots.front().size();
    for (int j = 0; j < dof; ++j) {
        const double motion_thresh = (j >= std::max(0, dof - 3)) ? 1.2e-3 : 2.5e-3;
        const double idle_thresh = 2.5e-4;
        for (std::size_t idle_start_seg = 1; idle_start_seg + 2 < n; ++idle_start_seg) {
            const double first_idle_delta =
                path->q_knots[idle_start_seg].v[j] - path->q_knots[idle_start_seg - 1].v[j];
            if (std::abs(first_idle_delta) > idle_thresh) {
                continue;
            }

            std::size_t idle_end_seg = idle_start_seg;
            while (idle_end_seg + 1 < n) {
                const double delta =
                    path->q_knots[idle_end_seg].v[j] - path->q_knots[idle_end_seg - 1].v[j];
                if (std::abs(delta) > idle_thresh) {
                    break;
                }
                ++idle_end_seg;
            }
            if (idle_end_seg >= n) {
                break;
            }

            const std::size_t active_start_seg = idle_end_seg;
            const double first_active_delta =
                path->q_knots[active_start_seg].v[j] - path->q_knots[active_start_seg - 1].v[j];
            if (std::abs(first_active_delta) < motion_thresh) {
                idle_start_seg = active_start_seg;
                continue;
            }

            const int motion_sign = (first_active_delta > 0.0) ? 1 : -1;
            std::size_t active_end_seg = active_start_seg;
            double active_total = 0.0;
            while (active_end_seg < n) {
                const double delta =
                    path->q_knots[active_end_seg].v[j] - path->q_knots[active_end_seg - 1].v[j];
                if (std::abs(delta) <= idle_thresh) {
                    break;
                }
                const int sign = (delta > 0.0) ? 1 : -1;
                if (sign != motion_sign) {
                    break;
                }
                active_total += delta;
                ++active_end_seg;
            }
            if (std::abs(active_total) < motion_thresh) {
                idle_start_seg = active_start_seg;
                continue;
            }

            const std::size_t start_knot = idle_start_seg - 1;
            const std::size_t end_knot = active_end_seg - 1;
            if (end_knot <= start_knot + 2) {
                idle_start_seg = active_end_seg;
                continue;
            }
            if ((end_knot - start_knot) > 9) {
                idle_start_seg = active_end_seg;
                continue;
            }

            const double q_start = path->q_knots[start_knot].v[j];
            const double q_end = path->q_knots[end_knot].v[j];
            const double total = q_end - q_start;
            if (std::abs(total) < motion_thresh || ((total > 0.0) ? 1 : -1) != motion_sign) {
                idle_start_seg = active_end_seg;
                continue;
            }

            for (std::size_t knot = start_knot + 1; knot < end_knot; ++knot) {
                const double alpha =
                    static_cast<double>(knot - start_knot) / static_cast<double>(end_knot - start_knot);
                const double eased = 0.5 - 0.5 * std::cos(M_PI * alpha);
                path->q_knots[knot].v[j] = q_start + eased * total;
            }
            idle_start_seg = active_end_seg;
        }
    }
}

std::vector<double> BuildCartesianPreferredSegmentDurations(const CartesianMotionPlanResult& plan,
                                                            bool use_escape_start,
                                                            double tcp_v_lin_limit_m_s,
                                                            double tcp_a_lin_limit_m_s2) {
    if (plan.line_result.reference_path.waypoints.size() < 2 || plan.combined_joint_path.q_knots.size() < 2) {
        return {};
    }

    const std::size_t line_segments = plan.line_result.reference_path.waypoints.size() - 1;
    const std::size_t total_segments = plan.combined_joint_path.q_knots.size() - 1;
    std::vector<double> preferred(total_segments, 0.0);

    std::size_t line_offset = 0;
    if (use_escape_start && plan.line_result.joint_path.q_knots.size() <= plan.combined_joint_path.q_knots.size()) {
        line_offset = plan.combined_joint_path.q_knots.size() - plan.line_result.joint_path.q_knots.size();
    }
    if (line_offset + line_segments > total_segments) {
        return {};
    }

    const double path_pos_m = plan.line_result.reference_path.total_pos_m;
    if (!(path_pos_m > 1e-9) || !(tcp_v_lin_limit_m_s > 1e-9) || !(tcp_a_lin_limit_m_s2 > 1e-9)) {
        return {};
    }

    const double path_rot_rad = plan.line_result.reference_path.total_rot_rad;
    const bool orientation_dominant = IsOrientationDominantShortMoveL(path_pos_m, path_rot_rad);
    const double effective_distance_m =
        orientation_dominant ? std::max(path_pos_m, 0.18 * path_rot_rad) : path_pos_m;
    const bool ultra_short = effective_distance_m <= 0.06;
    const PreferredDurationProfile profile = GetPreferredDurationProfile();
    const bool use_s_curve = (profile == PreferredDurationProfile::SCurve);
    const bool use_curve_smooth = (profile == PreferredDurationProfile::CurveSmooth);
    const double total_time_s =
        use_curve_smooth
            ? ComputeCurveSmoothDuration(effective_distance_m, tcp_v_lin_limit_m_s, tcp_a_lin_limit_m_s2)
            : (use_s_curve
            ? ComputeSCurveDuration(effective_distance_m, tcp_v_lin_limit_m_s, tcp_a_lin_limit_m_s2)
            : ((ultra_short && !orientation_dominant)
                   ? ComputeCruiseBiasedDuration(effective_distance_m,
                                                 tcp_v_lin_limit_m_s,
                                                 tcp_a_lin_limit_m_s2,
                                                 0.18)
                   : ComputeTrapezoidDuration(effective_distance_m,
                                              tcp_v_lin_limit_m_s,
                                              tcp_a_lin_limit_m_s2)));
    if (!(total_time_s > 0.0) || !std::isfinite(total_time_s)) {
        return {};
    }
    if (MovelDiagLogEnabled()) {
        std::cout << "[MoveLDiag] preferred_profile=" << PreferredDurationProfileName(profile)
                  << " effective_distance_m=" << effective_distance_m
                  << " preferred_total_t=" << total_time_s << "\n" << std::flush;
    }

    for (std::size_t i = 1; i < plan.line_result.reference_path.waypoints.size(); ++i) {
        const double d_prev = path_pos_m * plan.line_result.reference_path.waypoints[i - 1].s;
        const double d_curr = path_pos_m * plan.line_result.reference_path.waypoints[i].s;
        const double s_prev = plan.line_result.reference_path.waypoints[i - 1].s;
        const double s_curr = plan.line_result.reference_path.waypoints[i].s;
        const double eff_prev = effective_distance_m * s_prev;
        const double eff_curr = effective_distance_m * s_curr;
        const double t_prev =
            use_curve_smooth
                ? InvertCurveSmoothDistance(eff_prev, effective_distance_m, tcp_v_lin_limit_m_s, tcp_a_lin_limit_m_s2)
                : (use_s_curve
                ? InvertSCurveDistance(eff_prev, effective_distance_m, tcp_v_lin_limit_m_s, tcp_a_lin_limit_m_s2)
                : ((ultra_short && !orientation_dominant)
                       ? InvertCruiseBiasedDistance(eff_prev,
                                                    effective_distance_m,
                                                    tcp_v_lin_limit_m_s,
                                                    tcp_a_lin_limit_m_s2,
                                                    0.18)
                       : InvertTrapezoidDistance(eff_prev,
                                                 effective_distance_m,
                                                 tcp_v_lin_limit_m_s,
                                                 tcp_a_lin_limit_m_s2)));
        const double t_curr =
            use_curve_smooth
                ? InvertCurveSmoothDistance(eff_curr, effective_distance_m, tcp_v_lin_limit_m_s, tcp_a_lin_limit_m_s2)
                : (use_s_curve
                ? InvertSCurveDistance(eff_curr, effective_distance_m, tcp_v_lin_limit_m_s, tcp_a_lin_limit_m_s2)
                : ((ultra_short && !orientation_dominant)
                       ? InvertCruiseBiasedDistance(eff_curr,
                                                    effective_distance_m,
                                                    tcp_v_lin_limit_m_s,
                                                    tcp_a_lin_limit_m_s2,
                                                    0.18)
                       : InvertTrapezoidDistance(eff_curr,
                                                 effective_distance_m,
                                                 tcp_v_lin_limit_m_s,
                                                 tcp_a_lin_limit_m_s2)));
        preferred[line_offset + i - 1] = std::max(1e-6, t_curr - t_prev);
    }

    if ((ultra_short && !orientation_dominant) || use_s_curve || use_curve_smooth) {
        std::vector<std::size_t> mid_indices;
        mid_indices.reserve(line_segments);
        for (std::size_t i = 1; i < plan.line_result.reference_path.waypoints.size(); ++i) {
            const double s_mid = 0.5 * (plan.line_result.reference_path.waypoints[i - 1].s +
                                        plan.line_result.reference_path.waypoints[i].s);
            if (s_mid >= 0.20 && s_mid <= 0.80) {
                mid_indices.push_back(line_offset + i - 1);
            }
        }

        if (!mid_indices.empty()) {
            double mid_mean = 0.0;
            for (std::size_t idx : mid_indices) {
                mid_mean += preferred[idx];
            }
            mid_mean /= static_cast<double>(mid_indices.size());

            for (std::size_t idx : mid_indices) {
                double blend_alpha = 0.55;
                double lo = 0.82 * mid_mean;
                double hi = 1.12 * mid_mean;
                if (use_s_curve) {
                    blend_alpha = 0.70;
                    lo = 0.90 * mid_mean;
                    hi = 1.06 * mid_mean;
                } else if (use_curve_smooth) {
                    blend_alpha = 0.65;
                    lo = 0.88 * mid_mean;
                    hi = 1.08 * mid_mean;
                }
                const double blended = (1.0 - blend_alpha) * mid_mean + blend_alpha * preferred[idx];
                preferred[idx] = ClampScalar(blended, lo, hi);
            }

            double preferred_total = 0.0;
            for (double dt : preferred) preferred_total += dt;
            if (preferred_total > 1e-9) {
                const double scale = total_time_s / preferred_total;
                for (double& dt : preferred) {
                    dt = std::max(1e-6, dt * scale);
                }
            }
        }
    }
    return preferred;
}

}  // namespace

CartesianMotionPlanner::CartesianMotionPlanner(const JointSpaceMapper& mapper,
                                               const SingularityEscapePlanner& escape_planner,
                                               const CartesianLinePlanner& line_planner,
                                               const TrajectoryTimeParameterizer& time_parameterizer)
    : mapper_(mapper),
      escape_planner_(escape_planner),
      line_planner_(line_planner),
      time_parameterizer_(time_parameterizer) {}

JointPath CartesianMotionPlanner::ConcatenateJointPaths(const JointPath& prefix,
                                                        const JointPath& suffix) {
    JointPath out;
    out.q_knots = prefix.q_knots;
    if (suffix.q_knots.empty()) {
        return out;
    }
    std::size_t start = 0;
    if (!out.q_knots.empty() && out.q_knots.back().size() == suffix.q_knots.front().size()) {
        const Eigen::VectorXd delta = out.q_knots.back().v - suffix.q_knots.front().v;
        if (delta.norm() <= 1e-12) {
            start = 1;
        }
    }
    for (std::size_t i = start; i < suffix.q_knots.size(); ++i) {
        out.q_knots.push_back(suffix.q_knots[i]);
    }
    return out;
}

void CartesianMotionPlanner::UnwrapEquivalentJoints(JointPath* path) const {
    if (path == nullptr || path->q_knots.size() < 2) {
        return;
    }

    const JointLimits limits = mapper_.limits();
    if (limits.q_min.size() != mapper_.dof() || limits.q_max.size() != mapper_.dof()) {
        return;
    }

    constexpr double kTwoPi = 2.0 * M_PI;
    for (std::size_t i = 1; i < path->q_knots.size(); ++i) {
        Eigen::VectorXd& q_curr = path->q_knots[i].v;
        const Eigen::VectorXd& q_prev = path->q_knots[i - 1].v;
        for (int j = 0; j < q_curr.size(); ++j) {
            const double qmin = limits.q_min[j];
            const double qmax = limits.q_max[j];
            if (!std::isfinite(qmin) || !std::isfinite(qmax) || (qmax - qmin) < (kTwoPi - 1e-3)) {
                continue;
            }

            const double base = q_curr[j];
            double best = base;
            double best_dist = std::abs(base - q_prev[j]);
            for (int k : {-1, 1}) {
                const double candidate = base + k * kTwoPi;
                if (candidate < qmin || candidate > qmax) {
                    continue;
                }
                const double dist = std::abs(candidate - q_prev[j]);
                if (dist + 1e-9 < best_dist && (best_dist - dist) > 0.25) {
                    best = candidate;
                    best_dist = dist;
                }
            }
            q_curr[j] = best;
        }
    }
}

void CartesianMotionPlanner::SuppressLowNetOscillationJoints(JointPath* path) {
    if (path == nullptr || path->q_knots.size() < 3) {
        return;
    }

    const int dof = path->q_knots.front().size();
    const int knot_count = static_cast<int>(path->q_knots.size());
    for (int j = 0; j < dof; ++j) {
        double total_variation = 0.0;
        int sign_flips = 0;
        double prev_step = path->q_knots[1].v[j] - path->q_knots[0].v[j];
        total_variation += std::abs(prev_step);
        for (int i = 2; i < knot_count; ++i) {
            const double step = path->q_knots[i].v[j] - path->q_knots[i - 1].v[j];
            total_variation += std::abs(step);
            if (std::abs(prev_step) > 1e-9 && std::abs(step) > 1e-9 && prev_step * step < 0.0) {
                ++sign_flips;
            }
            prev_step = step;
        }

        const double start = path->q_knots.front().v[j];
        const double end = path->q_knots.back().v[j];
        const double net_motion = end - start;
        const double abs_net = std::abs(net_motion);
        const double tv_over_net = total_variation / std::max(1e-9, abs_net);

        const double minor_net_limit = (j >= std::max(0, dof - 3)) ? 0.03 : 0.008;
        const bool suppress_low_net =
            sign_flips >= 1 &&
            abs_net <= 1e-3 &&
            total_variation >= 1e-4 &&
            tv_over_net >= 4.0;
        const bool suppress_minor_countertrend =
            sign_flips == 1 &&
            abs_net <= minor_net_limit &&
            total_variation >= 5e-4 &&
            tv_over_net >= 1.08 &&
            tv_over_net <= 2.60;
        const bool suppress = suppress_low_net || suppress_minor_countertrend;
        if (!suppress) {
            continue;
        }

        for (int i = 1; i < knot_count - 1; ++i) {
            const double alpha = static_cast<double>(i) / static_cast<double>(knot_count - 1);
            path->q_knots[i].v[j] = (1.0 - alpha) * start + alpha * end;
        }
    }
}

void CartesianMotionPlanner::SmoothHighOscillationJoints(JointPath* path) {
    if (path == nullptr || path->q_knots.size() < 5) {
        return;
    }

    const int dof = path->q_knots.front().size();
    const int knot_count = static_cast<int>(path->q_knots.size());
    for (int j = 0; j < dof; ++j) {
        double total_variation = 0.0;
        int sign_flips = 0;
        double prev_step = path->q_knots[1].v[j] - path->q_knots[0].v[j];
        total_variation += std::abs(prev_step);
        for (int i = 2; i < knot_count; ++i) {
            const double step = path->q_knots[i].v[j] - path->q_knots[i - 1].v[j];
            total_variation += std::abs(step);
            if (std::abs(prev_step) > 1e-9 && std::abs(step) > 1e-9 && prev_step * step < 0.0) {
                ++sign_flips;
            }
            prev_step = step;
        }

        const double start = path->q_knots.front().v[j];
        const double end = path->q_knots.back().v[j];
        const double net_motion = end - start;
        const double abs_net = std::abs(net_motion);
        const double tv_over_net = total_variation / std::max(1e-9, abs_net);

        const bool smooth =
            sign_flips >= 2 &&
            total_variation >= 1e-4 &&
            (tv_over_net >= 6.0 || abs_net <= 5e-4);
        if (!smooth) {
            continue;
        }

        std::vector<double> original(static_cast<std::size_t>(knot_count));
        std::vector<double> filtered(static_cast<std::size_t>(knot_count));
        for (int i = 0; i < knot_count; ++i) {
            original[static_cast<std::size_t>(i)] = path->q_knots[i].v[j];
            filtered[static_cast<std::size_t>(i)] = original[static_cast<std::size_t>(i)];
        }

        for (int iter = 0; iter < 3; ++iter) {
            std::vector<double> next = filtered;
            for (int i = 1; i < knot_count - 1; ++i) {
                next[static_cast<std::size_t>(i)] =
                    0.25 * filtered[static_cast<std::size_t>(i - 1)] +
                    0.50 * filtered[static_cast<std::size_t>(i)] +
                    0.25 * filtered[static_cast<std::size_t>(i + 1)];
            }
            filtered.swap(next);
        }

        const double max_allowed_offset = std::max(5e-4, 0.35 * total_variation);
        for (int i = 1; i < knot_count - 1; ++i) {
            const std::size_t idx = static_cast<std::size_t>(i);
            const double delta = filtered[idx] - original[idx];
            const double clamped =
                std::max(-max_allowed_offset, std::min(max_allowed_offset, delta));
            path->q_knots[i].v[j] = original[idx] + clamped;
        }
        path->q_knots.front().v[j] = start;
        path->q_knots.back().v[j] = end;
    }
}

void SuppressCounterTrendIslands(JointPath* path) {
    if (path == nullptr || path->q_knots.size() < 5) {
        return;
    }

    const int dof = path->q_knots.front().size();
    const int knot_count = static_cast<int>(path->q_knots.size());
    for (int j = 0; j < dof; ++j) {
        const double start = path->q_knots.front().v[j];
        const double end = path->q_knots.back().v[j];
        const double net_motion = end - start;
        const double abs_net = std::abs(net_motion);
        if (abs_net < 2e-3) {
            continue;
        }

        const double dominant_sign = (net_motion > 0.0) ? 1.0 : -1.0;
        double total_variation = 0.0;
        double reverse_variation = 0.0;
        for (int i = 1; i < knot_count; ++i) {
            const double step = path->q_knots[i].v[j] - path->q_knots[i - 1].v[j];
            total_variation += std::abs(step);
            if (std::abs(step) > 1e-6 && step * dominant_sign < 0.0) {
                reverse_variation += std::abs(step);
            }
        }
        const double min_reverse_variation =
            (abs_net <= 0.02) ? 1.5e-4 : 8e-4;
        if (reverse_variation < min_reverse_variation ||
            reverse_variation > 0.28 * std::max(abs_net, total_variation)) {
            continue;
        }

        for (int seg = 2; seg < knot_count - 2; ++seg) {
            const double step = path->q_knots[seg].v[j] - path->q_knots[seg - 1].v[j];
            if (std::abs(step) <= 1e-6 || step * dominant_sign >= 0.0) {
                continue;
            }

            int run_end = seg;
            double run_variation = std::abs(step);
            while (run_end + 1 < knot_count - 1) {
                const double next_step = path->q_knots[run_end + 1].v[j] - path->q_knots[run_end].v[j];
                if (std::abs(next_step) <= 1e-6 || next_step * dominant_sign >= 0.0) {
                    break;
                }
                run_variation += std::abs(next_step);
                ++run_end;
            }

            const double prev_step = path->q_knots[seg - 1].v[j] - path->q_knots[seg - 2].v[j];
            const double next_step = path->q_knots[run_end + 1].v[j] - path->q_knots[run_end].v[j];
            if (std::abs(prev_step) <= 1e-6 || std::abs(next_step) <= 1e-6 ||
                prev_step * dominant_sign <= 0.0 || next_step * dominant_sign <= 0.0) {
                seg = run_end;
                continue;
            }
            if (run_variation > 0.18 * abs_net) {
                seg = run_end;
                continue;
            }

            const int start_idx = seg - 1;
            const int end_idx = run_end + 1;
            const double q0 = path->q_knots[start_idx].v[j];
            const double q1 = path->q_knots[end_idx].v[j];
            for (int k = start_idx + 1; k < end_idx; ++k) {
                const double alpha =
                    static_cast<double>(k - start_idx) / static_cast<double>(end_idx - start_idx);
                path->q_knots[k].v[j] = (1.0 - alpha) * q0 + alpha * q1;
            }
            seg = run_end;
        }
    }
}

void SuppressCounterTrendTail(JointPath* path) {
    if (path == nullptr || path->q_knots.size() < 4) {
        return;
    }

    const int dof = path->q_knots.front().size();
    const int knot_count = static_cast<int>(path->q_knots.size());
    for (int j = 0; j < dof; ++j) {
        const double start = path->q_knots.front().v[j];
        const double end = path->q_knots.back().v[j];
        const double net_motion = end - start;
        const double abs_net = std::abs(net_motion);
        if (abs_net < 2e-3) {
            continue;
        }

        const double dominant_sign = (net_motion > 0.0) ? 1.0 : -1.0;
        int tail_start = knot_count - 1;
        double reverse_variation = 0.0;
        while (tail_start >= 2) {
            const double step = path->q_knots[tail_start].v[j] - path->q_knots[tail_start - 1].v[j];
            if (std::abs(step) <= 1e-6) {
                --tail_start;
                continue;
            }
            if (step * dominant_sign >= 0.0) {
                break;
            }
            reverse_variation += std::abs(step);
            --tail_start;
        }
        ++tail_start;
        if (tail_start >= knot_count - 1 || tail_start < 2) {
            continue;
        }
        const double min_reverse_variation =
            (abs_net <= 0.02) ? 1.5e-4 : 8e-4;
        if (reverse_variation < min_reverse_variation || reverse_variation > 0.12 * abs_net) {
            continue;
        }

        // `tail_start` points to the first knot inside the reverse tail run.
        // The prior trend must be measured on the step immediately before the run.
        const double prior_step = path->q_knots[tail_start - 1].v[j] - path->q_knots[tail_start - 2].v[j];
        if (std::abs(prior_step) <= 1e-6 || prior_step * dominant_sign <= 0.0) {
            continue;
        }

        const int anchor_idx = tail_start - 2;
        if (anchor_idx < 0) {
            continue;
        }
        const double q0 = path->q_knots[anchor_idx].v[j];
        const double q1 = path->q_knots.back().v[j];
        const int span = (knot_count - 1) - anchor_idx;
        if (span < 2) {
            continue;
        }
        // Rebuild the full tail from one knot before the overshoot so the tail
        // converges monotonically to the endpoint instead of preserving a
        // small reverse run near the end.
        for (int k = anchor_idx + 1; k < knot_count - 1; ++k) {
            const double alpha = static_cast<double>(k - anchor_idx) / static_cast<double>(span);
            path->q_knots[k].v[j] = (1.0 - alpha) * q0 + alpha * q1;
        }
    }
}

void SmoothThinInteriorPlateaus(JointPath* path) {
    if (path == nullptr || path->q_knots.size() < 4) {
        return;
    }

    const int knot_count = static_cast<int>(path->q_knots.size());
    const int dof = path->q_knots.front().size();
    for (int i = 1; i < knot_count - 1; ++i) {
        const Eigen::VectorXd prev_step = path->q_knots[i].v - path->q_knots[i - 1].v;
        const Eigen::VectorXd next_step = path->q_knots[i + 1].v - path->q_knots[i].v;
        const double prev_norm = prev_step.norm();
        const double next_norm = next_step.norm();
        if (prev_norm < 1e-6 || next_norm < 1e-6) {
            continue;
        }

        const Eigen::VectorXd bridge = path->q_knots[i + 1].v - path->q_knots[i - 1].v;
        const double bridge_norm = bridge.norm();
        if (bridge_norm < 1e-6) {
            continue;
        }

        const double local_total = prev_norm + next_norm;
        const double plateau_ratio = std::min(prev_norm, next_norm) / std::max(prev_norm, next_norm);
        const double straightness =
            (prev_step.dot(next_step) / std::max(1e-9, prev_norm * next_norm));
        if (local_total > 0.08 || plateau_ratio < 0.08 || straightness < -0.20) {
            continue;
        }

        int active_joints = 0;
        int counter_joints = 0;
        for (int j = 0; j < dof; ++j) {
            const double a = prev_step[j];
            const double b = next_step[j];
            if (std::abs(a) < 8e-4 && std::abs(b) < 8e-4) {
                continue;
            }
            ++active_joints;
            if (a * b < -1e-6) {
                ++counter_joints;
            }
        }
        if (active_joints == 0 || counter_joints > std::max(1, active_joints / 3)) {
            continue;
        }

        const double alpha = prev_norm / std::max(1e-9, local_total);
        path->q_knots[i].v = (1.0 - alpha) * path->q_knots[i - 1].v + alpha * path->q_knots[i + 1].v;
    }
}

void ReblendNearStopBoundaries(JointPath* path) {
    if (path == nullptr || path->q_knots.size() < 5) {
        return;
    }

    const int knot_count = static_cast<int>(path->q_knots.size());
    const int dof = path->q_knots.front().size();
    for (int i = 1; i + 2 < knot_count; ++i) {
        const Eigen::VectorXd prev_step = path->q_knots[i].v - path->q_knots[i - 1].v;
        const Eigen::VectorXd mid_step = path->q_knots[i + 1].v - path->q_knots[i].v;
        const Eigen::VectorXd next_step = path->q_knots[i + 2].v - path->q_knots[i + 1].v;

        const double prev_norm = prev_step.norm();
        const double mid_norm = mid_step.norm();
        const double next_norm = next_step.norm();
        const double local_total = prev_norm + mid_norm + next_norm;
        if (local_total < 2e-3 || local_total > 0.16) {
            continue;
        }

        int active_joints = 0;
        int aligned_joints = 0;
        int thin_joints = 0;
        int counter_joints = 0;
        for (int j = 0; j < dof; ++j) {
            const double a = prev_step[j];
            const double b = mid_step[j];
            const double c = next_step[j];
            const double aggregate = path->q_knots[i + 2].v[j] - path->q_knots[i - 1].v[j];
            if (std::abs(aggregate) < 2e-3) {
                continue;
            }
            ++active_joints;
            const double sign = (aggregate > 0.0) ? 1.0 : -1.0;
            const bool prev_aligned = std::abs(a) < 6e-4 || a * sign > 0.0;
            const bool mid_aligned = std::abs(b) < 6e-4 || b * sign > 0.0;
            const bool next_aligned = std::abs(c) < 6e-4 || c * sign > 0.0;
            if (prev_aligned && mid_aligned && next_aligned) {
                ++aligned_joints;
            }
            if (a * sign < -1e-6 || b * sign < -1e-6 || c * sign < -1e-6) {
                ++counter_joints;
            }
            const double major = std::max({std::abs(a), std::abs(b), std::abs(c), 1e-9});
            if (std::min(std::abs(a), std::abs(b)) < 0.18 * major ||
                std::min(std::abs(b), std::abs(c)) < 0.18 * major) {
                ++thin_joints;
            }
        }
        if (active_joints == 0 || aligned_joints < std::max(1, active_joints - 1) ||
            thin_joints == 0 || counter_joints > 0) {
            continue;
        }

        const Eigen::VectorXd q0 = path->q_knots[i - 1].v;
        const Eigen::VectorXd q3 = path->q_knots[i + 2].v;
        const Eigen::VectorXd new_q1 = 0.74 * q0 + 0.26 * q3;
        const Eigen::VectorXd new_q2 = 0.42 * q0 + 0.58 * q3;
        path->q_knots[i].v = new_q1;
        path->q_knots[i + 1].v = new_q2;
    }
}

void ReblendSingleNearStopBoundary(JointPath* path) {
    if (path == nullptr || path->q_knots.size() < 4) {
        return;
    }

    const int knot_count = static_cast<int>(path->q_knots.size());
    const int dof = path->q_knots.front().size();
    for (int i = 1; i + 1 < knot_count; ++i) {
        const Eigen::VectorXd prev_step = path->q_knots[i].v - path->q_knots[i - 1].v;
        const Eigen::VectorXd next_step = path->q_knots[i + 1].v - path->q_knots[i].v;
        const double prev_norm = prev_step.norm();
        const double next_norm = next_step.norm();
        if (prev_norm < 1e-6 || next_norm < 1e-6) {
            continue;
        }
        if (prev_norm + next_norm > 0.08) {
            continue;
        }

        int active_joints = 0;
        int bridge_joints = 0;
        int counter_joints = 0;
        for (int j = 0; j < dof; ++j) {
            const double a = prev_step[j];
            const double b = next_step[j];
            if (std::abs(a) < 8e-4 && std::abs(b) < 8e-4) {
                continue;
            }
            ++active_joints;
            if (a * b < -1e-6) {
                ++counter_joints;
                continue;
            }
            const double major = std::max(std::abs(a), std::abs(b));
            const double minor = std::min(std::abs(a), std::abs(b));
            if (minor < 0.22 * std::max(major, 1e-9)) {
                ++bridge_joints;
            }
        }
        if (active_joints == 0 || bridge_joints == 0 || counter_joints > 0) {
            continue;
        }

        const double alpha = prev_norm / std::max(1e-9, prev_norm + next_norm);
        Eigen::VectorXd target = (1.0 - alpha) * path->q_knots[i - 1].v + alpha * path->q_knots[i + 1].v;

        for (int j = 0; j < dof; ++j) {
            const double lo = std::min({path->q_knots[i - 1].v[j], path->q_knots[i].v[j], path->q_knots[i + 1].v[j]});
            const double hi = std::max({path->q_knots[i - 1].v[j], path->q_knots[i].v[j], path->q_knots[i + 1].v[j]});
            target[j] = ClampScalar(target[j], lo, hi);
        }
        path->q_knots[i].v = target;
    }
}

void EnforceMonotonicBoundaryWindow(JointPath* path) {
    if (path == nullptr || path->q_knots.size() < 5) {
        return;
    }

    const int knot_count = static_cast<int>(path->q_knots.size());
    const int dof = path->q_knots.front().size();
    for (int boundary = 1; boundary + 1 < knot_count - 1; ++boundary) {
        const int start_idx = std::max(0, boundary - 2);
        const int end_idx = std::min(knot_count - 1, boundary + 2);
        if (end_idx - start_idx < 3) {
            continue;
        }

        int rewritten_joints = 0;
        for (int j = 0; j < dof; ++j) {
            const double total = path->q_knots[end_idx].v[j] - path->q_knots[start_idx].v[j];
            if (std::abs(total) < 2e-3) {
                continue;
            }
            const int dominant_sign = (total > 0.0) ? 1 : -1;

            const double left = path->q_knots[boundary].v[j] - path->q_knots[boundary - 1].v[j];
            const double right = path->q_knots[boundary + 1].v[j] - path->q_knots[boundary].v[j];
            const double local_major = std::max({std::abs(left), std::abs(right), 1e-9});
            const bool near_stop = std::min(std::abs(left), std::abs(right)) < 0.20 * local_major;
            if (!near_stop) {
                continue;
            }

            bool counter = false;
            for (int k = start_idx + 1; k <= end_idx; ++k) {
                const double step = path->q_knots[k].v[j] - path->q_knots[k - 1].v[j];
                if (std::abs(step) < 5e-4) {
                    continue;
                }
                if (step * dominant_sign < 0.0) {
                    counter = true;
                    break;
                }
            }
            if (counter) {
                continue;
            }

            const double q0 = path->q_knots[start_idx].v[j];
            const double q1 = path->q_knots[end_idx].v[j];
            for (int k = start_idx + 1; k < end_idx; ++k) {
                const double alpha =
                    static_cast<double>(k - start_idx) / static_cast<double>(end_idx - start_idx);
                path->q_knots[k].v[j] = q0 + alpha * total;
            }
            ++rewritten_joints;
        }
        if (rewritten_joints == 0) {
            continue;
        }
    }
}

struct JointPathRiskMetrics {
    double worst_tv_over_net{1.0};
    double worst_abs_step{0.0};
    int worst_tv_joint{-1};
    int worst_step_joint{-1};
    int max_sign_flips{0};
    double risk_score{0.0};
};

JointPathRiskMetrics AnalyzeJointPathRisk(const JointPath& path) {
    JointPathRiskMetrics metrics;
    if (path.q_knots.size() < 2) {
        return metrics;
    }

    const int dof = path.q_knots.front().size();
    const int knot_count = static_cast<int>(path.q_knots.size());
    for (int j = 0; j < dof; ++j) {
        double total_variation = 0.0;
        double max_step = 0.0;
        int sign_flips = 0;
        double prev_step = 0.0;
        bool prev_valid = false;

        for (int i = 1; i < knot_count; ++i) {
            const double step = path.q_knots[static_cast<std::size_t>(i)].v[j] -
                                path.q_knots[static_cast<std::size_t>(i - 1)].v[j];
            const double abs_step = std::abs(step);
            total_variation += abs_step;
            max_step = std::max(max_step, abs_step);
            if (abs_step > 1e-6) {
                if (prev_valid && prev_step * step < 0.0) {
                    ++sign_flips;
                }
                prev_step = step;
                prev_valid = true;
            }
        }

        const double net_motion =
            path.q_knots.back().v[j] - path.q_knots.front().v[j];
        const double abs_net = std::abs(net_motion);
        double tv_over_net = 1.0;
        if (abs_net > 2e-3) {
            tv_over_net = total_variation / abs_net;
        } else {
            tv_over_net = 1.0 + total_variation / 2e-3;
        }
        tv_over_net = std::min(200.0, tv_over_net);

        if (tv_over_net > metrics.worst_tv_over_net) {
            metrics.worst_tv_over_net = tv_over_net;
            metrics.worst_tv_joint = j;
        }
        if (max_step > metrics.worst_abs_step) {
            metrics.worst_abs_step = max_step;
            metrics.worst_step_joint = j;
        }
        metrics.max_sign_flips = std::max(metrics.max_sign_flips, sign_flips);

        const double joint_risk =
            0.55 * tv_over_net + 0.85 * static_cast<double>(sign_flips) + 1.8 * max_step;
        metrics.risk_score = std::max(metrics.risk_score, joint_risk);
    }
    return metrics;
}

bool ShouldRevertConditionedPath(const JointPathRiskMetrics& before,
                                 const JointPathRiskMetrics& after) {
    const bool after_oscillatory =
        (after.max_sign_flips > 0 && after.worst_tv_over_net > 2.5) ||
        (after.worst_abs_step > 0.55);
    const double worsen_gate = std::max(before.risk_score + 0.35, 1.20 * before.risk_score);
    const bool significantly_worse = after.risk_score > worsen_gate;
    return after_oscillatory && significantly_worse;
}

double ComputeJointStepNorm(const QModel& a, const QModel& b) {
    return (b.v - a.v).norm();
}

double ComputeSplinePathLength(const JointPath& path) {
    double total = 0.0;
    for (std::size_t i = 1; i < path.q_knots.size(); ++i) {
        total += ComputeJointStepNorm(path.q_knots[i - 1], path.q_knots[i]);
    }
    return total;
}

double ComputeMonotoneEndpointTangent(double h0, double h1, double d0, double d1) {
    if (std::abs(d0) < 1e-12) {
        return 0.0;
    }
    double m = ((2.0 * h0 + h1) * d0 - h0 * d1) / std::max(1e-9, h0 + h1);
    if (m * d0 <= 0.0) {
        return 0.0;
    }
    if (d0 * d1 < 0.0 && std::abs(m) > std::abs(3.0 * d0)) {
        return 3.0 * d0;
    }
    return m;
}

std::vector<Eigen::VectorXd> BuildMonotoneJointTangents(const JointPath& path,
                                                        const std::vector<double>& h) {
    const int knot_count = static_cast<int>(path.q_knots.size());
    const int dof = path.q_knots.front().size();
    std::vector<Eigen::VectorXd> tangents(path.q_knots.size(), Eigen::VectorXd::Zero(dof));
    if (knot_count < 2) {
        return tangents;
    }

    std::vector<Eigen::VectorXd> secants(static_cast<std::size_t>(knot_count - 1), Eigen::VectorXd::Zero(dof));
    for (int i = 0; i + 1 < knot_count; ++i) {
        const double inv_h = 1.0 / std::max(1e-9, h[static_cast<std::size_t>(i)]);
        secants[static_cast<std::size_t>(i)] =
            (path.q_knots[static_cast<std::size_t>(i + 1)].v - path.q_knots[static_cast<std::size_t>(i)].v) * inv_h;
    }

    if (knot_count == 2) {
        tangents.front() = secants.front();
        tangents.back() = secants.front();
        return tangents;
    }

    for (int j = 0; j < dof; ++j) {
        tangents.front()[j] = ComputeMonotoneEndpointTangent(h[0], h[1], secants[0][j], secants[1][j]);
        tangents.back()[j] =
            ComputeMonotoneEndpointTangent(h[static_cast<std::size_t>(knot_count - 2)],
                                           h[static_cast<std::size_t>(knot_count - 3)],
                                           secants[static_cast<std::size_t>(knot_count - 2)][j],
                                           secants[static_cast<std::size_t>(knot_count - 3)][j]);

        for (int i = 1; i + 1 < knot_count; ++i) {
            const double d_prev = secants[static_cast<std::size_t>(i - 1)][j];
            const double d_next = secants[static_cast<std::size_t>(i)][j];
            if (std::abs(d_prev) < 1e-12 || std::abs(d_next) < 1e-12 || d_prev * d_next <= 0.0) {
                tangents[static_cast<std::size_t>(i)][j] = 0.0;
                continue;
            }
            const double h_prev = h[static_cast<std::size_t>(i - 1)];
            const double h_next = h[static_cast<std::size_t>(i)];
            const double w1 = 2.0 * h_next + h_prev;
            const double w2 = h_next + 2.0 * h_prev;
            tangents[static_cast<std::size_t>(i)][j] =
                (w1 + w2) / std::max(1e-9, (w1 / d_prev) + (w2 / d_next));
        }
    }
    return tangents;
}

Eigen::VectorXd EvaluateHermite(const Eigen::VectorXd& q0,
                                const Eigen::VectorXd& q1,
                                const Eigen::VectorXd& m0,
                                const Eigen::VectorXd& m1,
                                double h,
                                double u) {
    const double u2 = u * u;
    const double u3 = u2 * u;
    const double h00 = 2.0 * u3 - 3.0 * u2 + 1.0;
    const double h10 = u3 - 2.0 * u2 + u;
    const double h01 = -2.0 * u3 + 3.0 * u2;
    const double h11 = u3 - u2;
    return h00 * q0 + h10 * h * m0 + h01 * q1 + h11 * h * m1;
}

bool RebuildContinuousJointPath(JointPath* path) {
    if (path == nullptr || path->q_knots.size() < 4) {
        return false;
    }

    const double total_path_len = ComputeSplinePathLength(*path);
    if (!(total_path_len > 1e-4)) {
        return false;
    }

    std::vector<double> h;
    h.reserve(path->q_knots.size() - 1);
    for (std::size_t i = 1; i < path->q_knots.size(); ++i) {
        h.push_back(std::max(1e-4, ComputeJointStepNorm(path->q_knots[i - 1], path->q_knots[i])));
    }

    const std::vector<Eigen::VectorXd> tangents = BuildMonotoneJointTangents(*path, h);

    std::vector<QModel> rebuilt;
    rebuilt.reserve(path->q_knots.size() * 6);
    rebuilt.push_back(path->q_knots.front());

    constexpr double kMaxBlendStepRad = 0.04;
    constexpr int kMaxDensityBoost = 6;
    constexpr int kMaxSubdivisionsPerSegment = 64;
    for (std::size_t i = 0; i + 1 < path->q_knots.size(); ++i) {
        const Eigen::VectorXd& q0 = path->q_knots[i].v;
        const Eigen::VectorXd& q1 = path->q_knots[i + 1].v;
        const double seg_len = std::max(1e-4, h[i]);
        const double prev_tangent_norm = tangents[i].norm();
        const double next_tangent_norm = tangents[i + 1].norm();
        const double curvature_hint =
            (seg_len > 1e-6) ? (tangents[i + 1] - tangents[i]).norm() / seg_len : 0.0;
        const double complexity_hint =
            std::max({prev_tangent_norm, next_tangent_norm, curvature_hint});
        const double bounded_complexity_hint = ClampScalar(complexity_hint, 0.0, 14.0);
        const int density_boost = std::min(
            kMaxDensityBoost,
            1 + static_cast<int>(std::ceil(bounded_complexity_hint * 0.35)));
        int subdivisions =
            std::max(2, density_boost * static_cast<int>(std::ceil(seg_len / kMaxBlendStepRad)));
        subdivisions = std::min(subdivisions, kMaxSubdivisionsPerSegment);
        for (int sample = 1; sample < subdivisions; ++sample) {
            const double u = static_cast<double>(sample) / static_cast<double>(subdivisions);
            Eigen::VectorXd q = EvaluateHermite(q0,
                                                q1,
                                                tangents[i],
                                                tangents[i + 1],
                                                seg_len,
                                                u);
            for (int j = 0; j < q.size(); ++j) {
                const double lo = std::min(q0[j], q1[j]);
                const double hi = std::max(q0[j], q1[j]);
                if (std::abs(q1[j] - q0[j]) < 1e-9) {
                    q[j] = q0[j];
                } else {
                    q[j] = ClampScalar(q[j], lo, hi);
                }
            }
            rebuilt.push_back(QModel(q));
        }
        rebuilt.push_back(path->q_knots[i + 1]);
    }

    if (rebuilt.size() <= path->q_knots.size()) {
        return false;
    }
    path->q_knots = std::move(rebuilt);
    return true;
}

bool CartesianMotionPlanner::CanUsePreconditionWaypoint(const CartesianMotionPlanRequest& request) {
    if (request.q_ref_model.size() != request.q_start_model.size()) {
        return false;
    }
    const double q_ref_gap = (request.q_ref_model - request.q_start_model.v).norm();
    if (!(q_ref_gap > 1e-6)) {
        return false;
    }
    // For long cartesian MoveL with hard final pose closure, this fallback tends to replay
    // a distant global reference waypoint and burns large amounts of planning time.
    if (request.line_cfg.mode == CartesianLineTaskMode::PositionHardFinalPoseClosure &&
        q_ref_gap > 0.5) {
        return false;
    }
    return true;
}

bool CartesianMotionPlanner::TryPlanViaPreconditionWaypoint(const CartesianMotionPlanRequest& request,
                                                            double max_planning_time_ms,
                                                            CartesianMotionPlanResult* out,
                                                            std::string* error) const {
    if (out == nullptr) {
        if (error) {
            *error = "TryPlanViaPreconditionWaypoint output pointer is null.";
        }
        return false;
    }
    if (!CanUsePreconditionWaypoint(request)) {
        if (error) {
            *error = "Precondition waypoint is unavailable.";
        }
        return false;
    }

    JointPath pre_joint_path;
    pre_joint_path.q_knots.push_back(request.q_start_model);
    pre_joint_path.q_knots.push_back(QModel(request.q_ref_model));

    CartesianLinePlanRequest line_req;
    line_req.q_start_model = QModel(request.q_ref_model);
    line_req.q_ref_model = request.q_ref_model;
    line_req.target_tcp = request.target_tcp;
    line_req.cfg = MakeRobustLineRecoveryConfig(request.line_cfg, max_planning_time_ms);
    if (line_req.cfg.mode == CartesianLineTaskMode::Rigid6D) {
        line_req.cfg.mode = CartesianLineTaskMode::PositionHardFinalPoseClosure;
    }
    if (max_planning_time_ms > 1e-6 && std::isfinite(max_planning_time_ms)) {
        line_req.cfg.max_planning_time_ms =
            std::max(80.0, std::min(line_req.cfg.max_planning_time_ms, max_planning_time_ms));
    }

    CartesianLinePlanResult line_result;
    std::string line_error;
    if (!line_planner_.Plan(line_req, &line_result, &line_error)) {
        if (error) {
            *error = line_error.empty() ? line_result.report.reason : line_error;
        }
        return false;
    }

    out->line_result = line_result;
    out->combined_joint_path = ConcatenateJointPaths(pre_joint_path, line_result.joint_path);
    return true;
}

bool CartesianMotionPlanner::Plan(const CartesianMotionPlanRequest& request,
                                  CartesianMotionPlanResult* out,
                                  std::string* error) const {
    if (out == nullptr) {
        if (error) {
            *error = "Plan output pointer is null.";
        }
        return false;
    }
    *out = CartesianMotionPlanResult();
    const bool diag_log = MovelDiagLogEnabled();
    const auto t_total_begin = std::chrono::steady_clock::now();
    double solve_budget_s = GetSolveBudgetSeconds();
    if (request.line_cfg.max_planning_time_ms > 1e-6 &&
        std::isfinite(request.line_cfg.max_planning_time_ms)) {
        const double request_budget_s = request.line_cfg.max_planning_time_ms / 1000.0;
        const double solve_overhead_scale =
            std::max(1.0, std::min(3.0,
                                   GetEnvDoubleOrDefault("SIMDIAG_CART_SOLVE_OVERHEAD_SCALE", 1.20)));
        const double solve_budget_floor_s =
            std::max(0.20, std::min(5.0,
                                    GetEnvDoubleOrDefault("SIMDIAG_CART_SOLVE_BUDGET_FLOOR_S", 0.35)));
        const double solve_budget_ceil_s =
            std::max(0.50, std::min(30.0,
                                    GetEnvDoubleOrDefault("SIMDIAG_CART_SOLVE_BUDGET_CEIL_S", 8.0)));
        const double capped_budget_s =
            std::max(solve_budget_floor_s, request_budget_s * solve_overhead_scale);
        // Keep the default global budget as baseline, but allow expansion for
        // larger MoveL requests so fixed 3s caps do not prematurely timeout.
        solve_budget_s = std::min(solve_budget_ceil_s,
                                  std::max(solve_budget_s, capped_budget_s));
    }
    if (diag_log) {
        std::cout << "[MoveLDiag] planner.begin q_start=" << request.q_start_model.v.transpose()
                  << " q_ref_size=" << request.q_ref_model.size()
                  << " budget_s=" << solve_budget_s << "\n" << std::flush;
    }

    SingularityEscapeRequest escape_req;
    escape_req.q_start_model = request.q_start_model;
    escape_req.q_ref_model = request.q_ref_model;
    escape_req.cfg = request.escape_cfg;

    std::string escape_error;
    const auto t_escape_begin = std::chrono::steady_clock::now();
    const bool escape_ok = escape_planner_.Plan(escape_req, &out->escape_result, &escape_error);
    const double escape_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_escape_begin).count();
    const bool escape_plan_ok = escape_ok && out->escape_result.ok;
    const bool escape_applied = escape_plan_ok && out->escape_result.report.escape_applied;
    const bool escape_partial = escape_applied && out->escape_result.report.reason == "partial_escape";
    const bool use_escape_start = escape_applied && !escape_partial;
    bool line_used_escape_start = use_escape_start;
    if (diag_log) {
        std::cout << "[MoveLDiag] planner.escape ok=" << (escape_ok ? 1 : 0)
                  << " applied=" << (escape_applied ? 1 : 0)
                  << " use_escape_start=" << (use_escape_start ? 1 : 0)
                  << " elapsed_ms=" << escape_ms
                  << " report_reason=" << out->escape_result.report.reason
                  << " err=" << escape_error << "\n" << std::flush;
    }
    if (IsSolveBudgetExceeded(t_total_begin, solve_budget_s)) {
        out->fail_code = CartesianMotionPlanFailCode::EscapeFailure;
        out->reason = "Cartesian planner budget exceeded after escape stage.";
        if (error) *error = out->reason;
        return false;
    }

    CartesianLinePlanRequest line_req;
    line_req.q_start_model = use_escape_start ? out->escape_result.q_escape_model : request.q_start_model;
    line_req.q_ref_model = request.q_ref_model;
    line_req.target_tcp = request.target_tcp;
    line_req.cfg = request.line_cfg;
    const double line_budget_ms = RemainingSolveBudgetMs(t_total_begin, solve_budget_s) * 0.82;
    line_req.cfg.max_planning_time_ms = std::max(120.0, std::min(line_req.cfg.max_planning_time_ms, line_budget_ms));

    std::string line_error;
    const auto t_line_begin = std::chrono::steady_clock::now();
    if (diag_log) {
        std::cout << "[MoveLDiag] planner.line.begin q_line_start="
                  << line_req.q_start_model.v.transpose() << "\n" << std::flush;
    }
    if (!line_planner_.Plan(line_req, &out->line_result, &line_error)) {
        bool recovered = false;
        const double recovery_budget_ms = RemainingSolveBudgetMs(t_total_begin, solve_budget_s) * 0.80;
        if (recovery_budget_ms >= 180.0) {
            CartesianLinePlanRequest recovery_req = line_req;
            recovery_req.cfg = MakeRobustLineRecoveryConfig(line_req.cfg, recovery_budget_ms);
            CartesianLinePlanResult recovery_result;
            std::string recovery_error;
            if (line_planner_.Plan(recovery_req, &recovery_result, &recovery_error)) {
                recovered = true;
                out->line_result = recovery_result;
                line_error.clear();
                out->combined_joint_path = use_escape_start
                                               ? ConcatenateJointPaths(out->escape_result.escape_joint_path,
                                                                       out->line_result.joint_path)
                                               : out->line_result.joint_path;
            } else if (!recovery_error.empty()) {
                line_error = recovery_error;
            }
        }
        if (!recovered) {
        // A partial singularity escape often improves sigma but can still destabilize
        // downstream line search. For safety and robustness, treat it as a backup start.
        if (escape_partial && !line_used_escape_start &&
            !IsSolveBudgetExceeded(t_total_begin, solve_budget_s)) {
                const double partial_escape_retry_budget_ms =
                    RemainingSolveBudgetMs(t_total_begin, solve_budget_s) * 0.75;
            if (partial_escape_retry_budget_ms >= 180.0) {
                CartesianLinePlanRequest partial_escape_retry_req = line_req;
                partial_escape_retry_req.q_start_model = out->escape_result.q_escape_model;
                partial_escape_retry_req.cfg =
                    MakeRobustLineRecoveryConfig(line_req.cfg, partial_escape_retry_budget_ms);
                CartesianLinePlanResult partial_escape_retry_result;
                std::string partial_escape_retry_error;
                if (line_planner_.Plan(partial_escape_retry_req,
                                       &partial_escape_retry_result,
                                       &partial_escape_retry_error)) {
                    recovered = true;
                    line_used_escape_start = true;
                    out->reason = "ok_via_partial_escape_retry";
                    out->line_result = partial_escape_retry_result;
                    line_error.clear();
                    out->combined_joint_path =
                        ConcatenateJointPaths(out->escape_result.escape_joint_path,
                                              out->line_result.joint_path);
                    if (diag_log) {
                        std::cout << "[MoveLDiag] planner.line.partial_escape_retry.ok knots="
                                  << out->line_result.joint_path.q_knots.size()
                                  << " ref_wp=" << out->line_result.report.num_reference_waypoints
                                  << " solved_wp=" << out->line_result.report.num_solved_waypoints
                                  << " seeds=" << out->line_result.report.num_seed_candidates_generated
                                  << " ik_calls=" << out->line_result.report.num_ik_calls
                                  << " recurse_calls=" << out->line_result.report.num_recursive_calls
                                  << " max_depth=" << out->line_result.report.max_subdivide_depth_reached
                                  << "\n" << std::flush;
                    }
                } else if (!partial_escape_retry_error.empty()) {
                    line_error = partial_escape_retry_error;
                    if (diag_log) {
                        std::cout << "[MoveLDiag] planner.line.partial_escape_retry.fail reason="
                                  << partial_escape_retry_error << "\n" << std::flush;
                    }
                }
            }
        }
        // Last-resort global retry:
        // If line search still fails, relax to position-hard final closure.
        // This avoids fixed-timeout failures on short tool-relative translations
        // near singular regions while keeping final closure behavior explicit.
        if (!recovered &&
            line_req.cfg.mode != CartesianLineTaskMode::PositionHardFinalPoseClosure &&
            !IsSolveBudgetExceeded(t_total_begin, solve_budget_s)) {
            const double pos_hard_retry_budget_ms =
                RemainingSolveBudgetMs(t_total_begin, solve_budget_s) * 0.70;
            if (pos_hard_retry_budget_ms >= 180.0) {
                CartesianLinePlanRequest pos_hard_retry_req = line_req;
                pos_hard_retry_req.cfg =
                    MakeRobustLineRecoveryConfig(line_req.cfg, pos_hard_retry_budget_ms);
                pos_hard_retry_req.cfg.mode = CartesianLineTaskMode::PositionHardFinalPoseClosure;
                pos_hard_retry_req.cfg.path_pos_tolerance_m =
                    std::max(pos_hard_retry_req.cfg.path_pos_tolerance_m, 2.0e-3);
                pos_hard_retry_req.cfg.path_rot_tolerance_rad =
                    std::max(pos_hard_retry_req.cfg.path_rot_tolerance_rad, 2.0e-2);
                CartesianLinePlanResult pos_hard_retry_result;
                std::string pos_hard_retry_error;
                if (line_planner_.Plan(pos_hard_retry_req,
                                       &pos_hard_retry_result,
                                       &pos_hard_retry_error)) {
                    recovered = true;
                    out->reason = "ok_via_position_hard_retry";
                    out->line_result = pos_hard_retry_result;
                    line_error.clear();
                    out->combined_joint_path = line_used_escape_start
                                                   ? ConcatenateJointPaths(out->escape_result.escape_joint_path,
                                                                           out->line_result.joint_path)
                                                   : out->line_result.joint_path;
                    if (diag_log) {
                        std::cout << "[MoveLDiag] planner.line.position_hard_retry.ok knots="
                                  << out->line_result.joint_path.q_knots.size()
                                  << " mode=PositionHardFinalPoseClosure"
                                  << "\n" << std::flush;
                    }
                } else if (!pos_hard_retry_error.empty()) {
                    line_error = pos_hard_retry_error;
                    if (diag_log) {
                        std::cout << "[MoveLDiag] planner.line.position_hard_retry.fail reason="
                                  << pos_hard_retry_error << "\n" << std::flush;
                    }
                }
            }
        }
        if (!recovered) {
        const double line_ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_line_begin).count();
        if (diag_log) {
            std::cout << "[MoveLDiag] planner.line.fail reason="
                      << " elapsed_ms=" << line_ms
                      << " "
                      << (line_error.empty() ? out->line_result.report.reason : line_error) << "\n" << std::flush;
        }
        std::string fallback_error;
        const double fallback_budget_ms = RemainingSolveBudgetMs(t_total_begin, solve_budget_s) * 0.55;
        if (!IsSolveBudgetExceeded(t_total_begin, solve_budget_s) &&
            fallback_budget_ms >= 80.0 &&
            TryPlanViaPreconditionWaypoint(request, fallback_budget_ms, out, &fallback_error)) {
            out->reason = "ok_via_precondition_waypoint";
        } else {
        out->fail_code = escape_ok ? CartesianMotionPlanFailCode::CartesianFailure
                                   : CartesianMotionPlanFailCode::EscapeFailure;
        out->reason = line_error.empty() ? out->line_result.report.reason : line_error;
        if (out->escape_result.report.ok || !escape_error.empty() || !out->escape_result.report.reason.empty()) {
            const std::string escape_reason = !escape_error.empty() ? escape_error : out->escape_result.report.reason;
            out->reason += " | escape_reason=" + escape_reason +
                           " escape_applied=" + std::to_string(out->escape_result.report.escape_applied ? 1 : 0) +
                           " escape_sigma_full=" + std::to_string(out->escape_result.report.escape_condition.sigma_min_full) +
                           " escape_sigma_pos=" + std::to_string(out->escape_result.report.escape_condition.sigma_min_pos);
        }
        out->reason += " | line_failed_ref=" + std::to_string(out->line_result.report.failed_reference_index) +
                       " line_failed_depth=" + std::to_string(out->line_result.report.failed_subdivide_depth);
        if (!fallback_error.empty()) {
            out->reason += " | precondition_fallback=" + fallback_error;
        }
        if (error) {
            *error = out->reason;
        }
        return false;
        }
        }
        }
    } else {
        const double line_ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_line_begin).count();
        if (diag_log) {
            std::cout << "[MoveLDiag] planner.line.ok knots="
                      << out->line_result.joint_path.q_knots.size()
                      << " ref_wp=" << out->line_result.report.num_reference_waypoints
                      << " solved_wp=" << out->line_result.report.num_solved_waypoints
                      << " seeds=" << out->line_result.report.num_seed_candidates_generated
                      << " ik_calls=" << out->line_result.report.num_ik_calls
                      << " recurse_calls=" << out->line_result.report.num_recursive_calls
                      << " max_depth=" << out->line_result.report.max_subdivide_depth_reached
                      << " failed_ref=" << out->line_result.report.failed_reference_index
                      << " failed_depth=" << out->line_result.report.failed_subdivide_depth
                      << " elapsed_ms=" << line_ms << "\n" << std::flush;
        }
        out->combined_joint_path = line_used_escape_start
                                       ? ConcatenateJointPaths(out->escape_result.escape_joint_path,
                                                               out->line_result.joint_path)
                                       : out->line_result.joint_path;
    }
    if (IsSolveBudgetExceeded(t_total_begin, solve_budget_s)) {
        out->fail_code = CartesianMotionPlanFailCode::CartesianFailure;
        out->reason = "Cartesian planner budget exceeded after line stage.";
        if (error) *error = out->reason;
        return false;
    }

    const JointPath pre_condition_path = out->combined_joint_path;
    const JointPathRiskMetrics pre_condition_metrics = AnalyzeJointPathRisk(pre_condition_path);
    const UnifiedPathConditioningConfig unified_conditioning_cfg =
        LoadUnifiedPathConditioningConfig();
    const bool legacy_conditioning_enabled = EnableLegacyPathConditioning();

    const auto t_condition_begin = std::chrono::steady_clock::now();
    UnwrapEquivalentJoints(&out->combined_joint_path);
    bool unified_conditioning_applied = false;
    if (unified_conditioning_cfg.enable) {
        unified_conditioning_applied =
            ApplyUnifiedJointPathConditioning(&out->combined_joint_path,
                                              unified_conditioning_cfg);
    } else if (legacy_conditioning_enabled) {
        SuppressLowNetOscillationJoints(&out->combined_joint_path);
        SmoothHighOscillationJoints(&out->combined_joint_path);
        SuppressCounterTrendIslands(&out->combined_joint_path);
        SuppressCounterTrendTail(&out->combined_joint_path);
        SmoothThinInteriorPlateaus(&out->combined_joint_path);
        ReblendNearStopBoundaries(&out->combined_joint_path);
        ReblendSingleNearStopBoundary(&out->combined_joint_path);
        EnforceMonotonicBoundaryWindow(&out->combined_joint_path);
        RedistributeDelayedTailActivation(&out->combined_joint_path,
                                          out->line_result.reference_path.total_pos_m,
                                          out->line_result.reference_path.total_rot_rad);
        RebalanceHeavyTerminalSegment(&out->combined_joint_path,
                                      out->line_result.reference_path.total_pos_m,
                                      out->line_result.reference_path.total_rot_rad);
    }
    bool rebuilt_continuous_path = false;
    if (EnableContinuousPathRebuild()) {
        rebuilt_continuous_path = RebuildContinuousJointPath(&out->combined_joint_path);
    }
    const JointPathRiskMetrics conditioned_metrics = AnalyzeJointPathRisk(out->combined_joint_path);
    const bool reverted_conditioning =
        ShouldRevertConditionedPath(pre_condition_metrics, conditioned_metrics);
    if (reverted_conditioning) {
        out->combined_joint_path = pre_condition_path;
        rebuilt_continuous_path = false;
    }
    const double condition_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_condition_begin).count();
    if (diag_log) {
        std::cout << "[MoveLDiag] planner.path.conditioned knots="
                  << out->combined_joint_path.q_knots.size()
                  << " risk_before=" << pre_condition_metrics.risk_score
                  << " risk_after=" << conditioned_metrics.risk_score
                  << " tv_over_net_after=" << conditioned_metrics.worst_tv_over_net
                  << " sign_flips_after=" << conditioned_metrics.max_sign_flips
                  << " max_step_after=" << conditioned_metrics.worst_abs_step
                  << " mode="
                  << (unified_conditioning_cfg.enable
                          ? "unified"
                          : (legacy_conditioning_enabled ? "legacy" : "pass_through"))
                  << " unified_applied=" << (unified_conditioning_applied ? 1 : 0)
                  << " reverted=" << (reverted_conditioning ? 1 : 0)
                  << " elapsed_ms=" << condition_ms << "\n" << std::flush;
    }

    double requested_pos_dist_m = std::numeric_limits<double>::infinity();
    double requested_rot_dist_rad = std::numeric_limits<double>::infinity();
    if (!out->line_result.reference_path.waypoints.empty()) {
        const pinocchio::SE3& pose_start = out->line_result.reference_path.waypoints.front().pose;
        const pinocchio::SE3& pose_target = out->line_result.reference_path.waypoints.back().pose;
        requested_pos_dist_m = (pose_target.translation() - pose_start.translation()).norm();
        requested_rot_dist_rad =
            pinocchio::log3(pose_start.rotation().transpose() * pose_target.rotation()).norm();
    }
    const double hard_rot_err_gate_rad = 0.60;
    if (out->line_result.report.max_rot_err_rad > hard_rot_err_gate_rad) {
        out->fail_code = CartesianMotionPlanFailCode::CartesianFailure;
        out->reason =
            "MoveL quality gate rejected excessive rotation drift."
            " rot_err=" + std::to_string(out->line_result.report.max_rot_err_rad);
        if (error) {
            *error = out->reason;
        }
        return false;
    }

    const bool hard_shape_gate =
        EnvFlagEnabled("SIMDIAG_CART_SHAPE_HARD_GATE", false);
    const bool severe_shape_oscillation =
        conditioned_metrics.worst_abs_step > 0.30 ||
        conditioned_metrics.worst_tv_over_net > 20.0;
    const bool severe_rot_drift = out->line_result.report.max_rot_err_rad > 0.20;
    if (hard_shape_gate && severe_shape_oscillation && severe_rot_drift) {
        out->fail_code = CartesianMotionPlanFailCode::CartesianFailure;
        out->reason =
            "MoveL quality gate rejected oscillatory plan."
            " rot_err=" + std::to_string(out->line_result.report.max_rot_err_rad) +
            " step=" + std::to_string(conditioned_metrics.worst_abs_step) +
            " tv_over_net=" + std::to_string(conditioned_metrics.worst_tv_over_net);
        if (error) {
            *error = out->reason;
        }
        return false;
    }

    const bool translation_dominant_move =
        std::isfinite(requested_pos_dist_m) &&
        std::isfinite(requested_rot_dist_rad) &&
        requested_pos_dist_m >= 0.03 &&
        requested_rot_dist_rad <= 0.20;
    if (translation_dominant_move && hard_shape_gate) {
        const double rot_err_gate =
            std::max(0.12, 20.0 * request.line_cfg.path_rot_tolerance_rad);
        const double max_step_gate_rad = 0.35;
        const double tv_over_net_gate = 25.0;
        if (out->line_result.report.max_rot_err_rad > rot_err_gate ||
            conditioned_metrics.worst_abs_step > max_step_gate_rad ||
            conditioned_metrics.worst_tv_over_net > tv_over_net_gate) {
            out->fail_code = CartesianMotionPlanFailCode::CartesianFailure;
            out->reason =
                "Translation-dominant MoveL quality gate rejected plan."
                " rot_err=" + std::to_string(out->line_result.report.max_rot_err_rad) +
                " step=" + std::to_string(conditioned_metrics.worst_abs_step) +
                " tv_over_net=" + std::to_string(conditioned_metrics.worst_tv_over_net);
            if (error) {
                *error = out->reason;
            }
            return false;
        }
    }

    if (IsSolveBudgetExceeded(t_total_begin, solve_budget_s)) {
        out->fail_code = CartesianMotionPlanFailCode::CartesianFailure;
        out->reason = "Cartesian planner budget exceeded after path conditioning.";
        if (error) *error = out->reason;
        return false;
    }

    TimeParameterizationRequest time_req;
    time_req.joint_path = out->combined_joint_path;
    time_req.cfg = request.time_cfg;
    time_req.cfg.translation_dominant_terminal_shaping = EnableTerminalShapingByDefault() &&
                                                         !IsOrientationDominantShortMoveL(
                                                             out->line_result.reference_path.total_pos_m,
                                                             out->line_result.reference_path.total_rot_rad);
    if (EnablePreferredDurationsByDefault() && !rebuilt_continuous_path) {
        time_req.preferred_segment_durations_s =
            BuildCartesianPreferredSegmentDurations(*out,
                                                    line_used_escape_start,
                                                    request.tcp_v_lin_limit_m_s,
                                                    request.tcp_a_lin_limit_m_s2);
    } else {
        time_req.preferred_segment_durations_s.clear();
    }

    std::string time_error;
    const auto t_time_begin = std::chrono::steady_clock::now();
    if (diag_log) {
        std::cout << "[MoveLDiag] planner.time.begin preferred_segments="
                  << time_req.preferred_segment_durations_s.size()
                  << " backend="
                  << (time_req.cfg.backend == TimeParameterizationBackend::Ruckig ? "ruckig"
                      : (time_req.cfg.backend == TimeParameterizationBackend::Septic ? "septic" : "quintic"))
                  << " budget_left_ms=" << RemainingSolveBudgetMs(t_total_begin, solve_budget_s)
                  << "\n" << std::flush;
    }
    if (!time_parameterizer_.Parameterize(time_req, &out->time_result, &time_error)) {
        const std::string primary_error =
            time_error.empty() ? out->time_result.report.reason : time_error;
        bool recovered = false;
        std::string recovery_error;

        if (time_req.cfg.allow_backend_recovery &&
            !IsSolveBudgetExceeded(t_total_begin, solve_budget_s)) {
            TimeParameterizationRequest fallback_req = time_req;
            if (time_req.cfg.backend == TimeParameterizationBackend::Ruckig) {
                fallback_req.cfg.backend = TimeParameterizationBackend::Septic;
                fallback_req.cfg.ruckig_enable_knot_velocity = false;
                fallback_req.cfg.septic_use_ruckig_duration_seed = true;
                fallback_req.cfg.segment_safety_scale =
                    std::max(fallback_req.cfg.segment_safety_scale, 1.10);
            } else if (time_req.cfg.backend == TimeParameterizationBackend::Septic) {
                fallback_req.cfg.backend = TimeParameterizationBackend::Ruckig;
                fallback_req.cfg.ruckig_enable_knot_velocity = true;
                // Keep fallback smooth and conservative; avoid a rough rescue profile.
                fallback_req.cfg.segment_safety_scale =
                    std::max(fallback_req.cfg.segment_safety_scale, 1.20);
                fallback_req.cfg.ruckig_velocity_limit_scale =
                    std::min(fallback_req.cfg.ruckig_velocity_limit_scale, 0.85);
                fallback_req.cfg.ruckig_acceleration_limit_scale =
                    std::min(fallback_req.cfg.ruckig_acceleration_limit_scale, 0.65);
                fallback_req.cfg.ruckig_jerk_limit_scale =
                    std::min(fallback_req.cfg.ruckig_jerk_limit_scale, 0.40);
                fallback_req.cfg.ruckig_knot_velocity_max_scale =
                    ClampScalar(std::max(fallback_req.cfg.ruckig_knot_velocity_max_scale, 0.25), 0.15, 0.45);
            }

            if (fallback_req.cfg.backend != time_req.cfg.backend &&
                time_parameterizer_.Parameterize(fallback_req, &out->time_result, &recovery_error)) {
                recovered = true;
                if (diag_log) {
                    std::cout << "[MoveLDiag] planner.time.recover backend="
                              << (fallback_req.cfg.backend == TimeParameterizationBackend::Ruckig
                                      ? "ruckig"
                                      : "septic")
                              << " primary_error=" << primary_error << "\n" << std::flush;
                }
            }
        }
        if (!time_req.cfg.allow_backend_recovery && MovelDiagLogEnabled()) {
            std::cout << "[MoveLDiag] planner.time.recover disabled by allow_backend_recovery=0\n"
                      << std::flush;
        }

        if (!recovered) {
            const double time_ms =
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_time_begin).count();
            if (diag_log) {
                std::cout << "[MoveLDiag] planner.time.fail reason="
                          << " elapsed_ms=" << time_ms
                          << " "
                          << (recovery_error.empty() ? primary_error : recovery_error)
                          << "\n" << std::flush;
            }
            out->fail_code = CartesianMotionPlanFailCode::TimeParameterizationFailure;
            out->reason = recovery_error.empty() ? primary_error : recovery_error;
            if (error) {
                *error = out->reason;
            }
            return false;
        }
    }
    if (diag_log) {
        const double time_ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_time_begin).count();
        const double total_ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_total_begin).count();
        std::cout << "[MoveLDiag] planner.time.ok total_t="
                  << out->time_result.report.total_time_s
                  << " points=" << out->time_result.report.num_output_points
                  << " elapsed_ms=" << time_ms << "\n" << std::flush;
        std::cout << "[MoveLDiag] planner.profile escape_ms=" << escape_ms
                  << " condition_ms=" << condition_ms
                  << " time_ms=" << time_ms
                  << " total_ms=" << total_ms << "\n" << std::flush;
    }

    out->ok = true;
    out->fail_code = CartesianMotionPlanFailCode::None;
    if (out->reason.empty()) {
        out->reason = "ok";
    }
    return true;
}

CartesianMotionPlanResult CartesianMotionPlanner::Plan(const CartesianMotionPlanRequest& request) const {
    CartesianMotionPlanResult out;
    std::string error;
    if (!Plan(request, &out, &error) && out.reason.empty()) {
        throw std::runtime_error(error);
    }
    return out;
}

}  // namespace robot
