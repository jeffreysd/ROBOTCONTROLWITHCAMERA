#include "sim_diagnostics.hpp"
#include "robot/case102_planner.hpp"
#include "robot/robot_app_motion_facade.hpp"
#include "robot/fake_servo_plant.hpp"
#include <pinocchio/spatial/se3.hpp>
#include <pinocchio/spatial/log.hpp>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <functional>
#include <iomanip>
#include <limits>
#include <iostream>
#include <chrono>
#include <fstream>
#include <map>
#include <random>
#include <sstream>
#include <string>

namespace SimDiag {

static inline const char* getenv_cstr(const char* key) {
    const char* v = std::getenv(key);
    return (v && *v) ? v : nullptr;
}
static inline bool getenv_bool(const char* key, bool defv) {
    const char* v = getenv_cstr(key);
    if (!v) return defv;
    if (!std::strcmp(v, "1") || !std::strcmp(v, "true") || !std::strcmp(v, "TRUE") || !std::strcmp(v, "yes")) return true;
    if (!std::strcmp(v, "0") || !std::strcmp(v, "false") || !std::strcmp(v, "FALSE") || !std::strcmp(v, "no")) return false;
    return defv;
}
static inline int getenv_int(const char* key, int defv) {
    const char* v = getenv_cstr(key);
    if (!v) return defv;
    try { return std::stoi(std::string(v)); } catch (...) { return defv; }
}
static inline double getenv_double(const char* key, double defv) {
    const char* v = getenv_cstr(key);
    if (!v) return defv;
    try { return std::stod(std::string(v)); } catch (...) { return defv; }
}
static inline bool parse_vec6_env(const char* key, Eigen::VectorXd& out6) {
    const char* v = getenv_cstr(key);
    if (!v) return false;

    std::string str(v);
    for (auto& ch : str) {
        if (ch == ',' || ch == ';') ch = ' ';
        if (ch == '[' || ch == ']' || ch == '(' || ch == ')' || ch == '{' || ch == '}') ch = ' ';
    }

    std::istringstream ss{str};
    Eigen::VectorXd tmp(6);
    for (int i = 0; i < 6; ++i) {
        if (!(ss >> tmp[i])) return false;
    }

    double extra = 0.0;
    if (ss >> extra) {
        std::cerr << "[SimDiag][WARN] " << key << " has more than 6 numbers; extra values are ignored." << std::endl;
    }

    if (!tmp.allFinite()) return false;
    out6 = tmp;
    return true;
}

static std::string default_output_root() {
    const char* env_dir = getenv_cstr("ROBOT_OUTPUT_DIR");
    std::filesystem::path dir = (env_dir && *env_dir)
        ? std::filesystem::path(env_dir)
        : (std::filesystem::path(__FILE__).parent_path().parent_path().parent_path() /
           "runtime_records" / "test_outputs");
    std::error_code ec;
    std::filesystem::create_directories(dir, ec);
    if (ec) {
        std::cerr << "[SimDiag][WARN] failed to create output dir: " << dir
                  << " err=" << ec.message() << "\n";
        return std::string(".");
    }
    return dir.string();
}

static std::string default_output_subdir(const std::string& leaf) {
    std::filesystem::path dir(default_output_root());
    dir /= leaf;
    std::error_code ec;
    std::filesystem::create_directories(dir, ec);
    if (ec) {
        std::cerr << "[SimDiag][WARN] failed to create subdir: " << dir
                  << " err=" << ec.message() << "\n";
        return default_output_root();
    }
    return dir.string();
}

Eigen::Matrix3d RpyXYZToR(const Eigen::Vector3d& rpy) {
    const double rx = rpy.x(), ry = rpy.y(), rz = rpy.z();
    const double cx = std::cos(rx), sx = std::sin(rx);
    const double cy = std::cos(ry), sy = std::sin(ry);
    const double cz = std::cos(rz), sz = std::sin(rz);

    Eigen::Matrix3d Rx, Ry, Rz;
    Rx << 1, 0, 0,
          0, cx, -sx,
          0, sx,  cx;
    Ry <<  cy, 0, sy,
           0, 1, 0,
          -sy, 0, cy;
    Rz << cz, -sz, 0,
          sz,  cz, 0,
          0,   0,  1;

    // fixed-angle XYZ convention used by your Manipulator's Pose_To_Rotation_Matrix: R = Rz*Ry*Rx
    return Rz * Ry * Rx;
}

static void PrintVecLine(const char* name, const Eigen::VectorXd& v) {
    std::cout << name << "=";
    for (int i = 0; i < v.size(); ++i) {
        std::cout << std::fixed << std::setprecision(6) << v[i];
        if (i + 1 < v.size()) std::cout << " ";
    }
    std::cout << "\n";
}

static std::string CsvEscape(const std::string& value) {
    std::string out = "\"";
    for (char ch : value) {
        if (ch == '"') {
            out += "\"\"";
        } else {
            out += ch;
        }
    }
    out += "\"";
    return out;
}

struct SmoothnessMetrics {
    double max_abs_dq{0.0};
    double max_abs_ddq{0.0};
    double max_abs_jerk_proxy{0.0};
    double rms_ddq{0.0};
    double rms_jerk_proxy{0.0};
    double ddq_peak_density{0.0};
    double jerk_sign_flip_density{0.0};
    double critical_joint_reverse_density{0.0};
    double internal_stop_density{0.0};
    double tcp_v_lin_cv_mid{0.0};
    double tcp_v_lin_plateau_ratio_mid{0.0};
    double max_abs_dq_p95{0.0};
    double max_abs_dq_p99{0.0};
    double max_abs_ddq_p95{0.0};
    double max_abs_ddq_p99{0.0};
    double max_abs_jerk_proxy_p95{0.0};
    double max_abs_jerk_proxy_p99{0.0};
    double rms_ddq_p95{0.0};
    double rms_ddq_p99{0.0};
    double rms_jerk_proxy_p95{0.0};
    double rms_jerk_proxy_p99{0.0};
    double ddq_peak_density_p95{0.0};
    double ddq_peak_density_p99{0.0};
    double jerk_sign_flip_density_p95{0.0};
    double jerk_sign_flip_density_p99{0.0};
    double critical_joint_reverse_density_p95{0.0};
    double critical_joint_reverse_density_p99{0.0};
    double internal_stop_density_p95{0.0};
    double internal_stop_density_p99{0.0};
    double tcp_v_lin_cv_mid_p95{0.0};
    double tcp_v_lin_cv_mid_p99{0.0};
    double tcp_v_lin_plateau_ratio_mid_p05{0.0};
    double tcp_v_lin_plateau_ratio_mid_p01{0.0};
};

struct AuditCounters {
    int attempted{0};
    int skipped{0};
    int total{0};
    int pass{0};
    int fail{0};
};

static double ComputePercentile(std::vector<double> values, double percentile) {
    if (values.empty()) return 0.0;
    percentile = std::max(0.0, std::min(100.0, percentile));
    std::sort(values.begin(), values.end());
    const double rank = (percentile / 100.0) * static_cast<double>(values.size() - 1);
    const std::size_t lo = static_cast<std::size_t>(std::floor(rank));
    const std::size_t hi = static_cast<std::size_t>(std::ceil(rank));
    if (lo == hi) return values[lo];
    const double alpha = rank - static_cast<double>(lo);
    return values[lo] + (values[hi] - values[lo]) * alpha;
}


struct SmoothnessAccumulator {
    SmoothnessMetrics maxima{};
    std::vector<double> max_abs_dq_samples;
    std::vector<double> max_abs_ddq_samples;
    std::vector<double> max_abs_jerk_proxy_samples;
    std::vector<double> rms_ddq_samples;
    std::vector<double> rms_jerk_proxy_samples;
    std::vector<double> ddq_peak_density_samples;
    std::vector<double> jerk_sign_flip_density_samples;
    std::vector<double> critical_joint_reverse_density_samples;
    std::vector<double> internal_stop_density_samples;
    std::vector<double> tcp_v_lin_cv_mid_samples;
    std::vector<double> tcp_v_lin_plateau_ratio_mid_samples;

    void Add(const SmoothnessMetrics& sm) {
        maxima.max_abs_dq = std::max(maxima.max_abs_dq, sm.max_abs_dq);
        maxima.max_abs_ddq = std::max(maxima.max_abs_ddq, sm.max_abs_ddq);
        maxima.max_abs_jerk_proxy = std::max(maxima.max_abs_jerk_proxy, sm.max_abs_jerk_proxy);
        maxima.rms_ddq = std::max(maxima.rms_ddq, sm.rms_ddq);
        maxima.rms_jerk_proxy = std::max(maxima.rms_jerk_proxy, sm.rms_jerk_proxy);
        maxima.ddq_peak_density = std::max(maxima.ddq_peak_density, sm.ddq_peak_density);
        maxima.jerk_sign_flip_density = std::max(maxima.jerk_sign_flip_density, sm.jerk_sign_flip_density);
        maxima.critical_joint_reverse_density =
            std::max(maxima.critical_joint_reverse_density, sm.critical_joint_reverse_density);
        maxima.internal_stop_density =
            std::max(maxima.internal_stop_density, sm.internal_stop_density);
        maxima.tcp_v_lin_cv_mid = std::max(maxima.tcp_v_lin_cv_mid, sm.tcp_v_lin_cv_mid);
        maxima.tcp_v_lin_plateau_ratio_mid = std::max(maxima.tcp_v_lin_plateau_ratio_mid, sm.tcp_v_lin_plateau_ratio_mid);

        max_abs_dq_samples.push_back(sm.max_abs_dq);
        max_abs_ddq_samples.push_back(sm.max_abs_ddq);
        max_abs_jerk_proxy_samples.push_back(sm.max_abs_jerk_proxy);
        rms_ddq_samples.push_back(sm.rms_ddq);
        rms_jerk_proxy_samples.push_back(sm.rms_jerk_proxy);
        ddq_peak_density_samples.push_back(sm.ddq_peak_density);
        jerk_sign_flip_density_samples.push_back(sm.jerk_sign_flip_density);
        critical_joint_reverse_density_samples.push_back(sm.critical_joint_reverse_density);
        internal_stop_density_samples.push_back(sm.internal_stop_density);
        tcp_v_lin_cv_mid_samples.push_back(sm.tcp_v_lin_cv_mid);
        tcp_v_lin_plateau_ratio_mid_samples.push_back(sm.tcp_v_lin_plateau_ratio_mid);
    }

    SmoothnessMetrics Finalize() const {
        SmoothnessMetrics out = maxima;
        out.max_abs_dq_p95 = ComputePercentile(max_abs_dq_samples, 95.0);
        out.max_abs_dq_p99 = ComputePercentile(max_abs_dq_samples, 99.0);
        out.max_abs_ddq_p95 = ComputePercentile(max_abs_ddq_samples, 95.0);
        out.max_abs_ddq_p99 = ComputePercentile(max_abs_ddq_samples, 99.0);
        out.max_abs_jerk_proxy_p95 = ComputePercentile(max_abs_jerk_proxy_samples, 95.0);
        out.max_abs_jerk_proxy_p99 = ComputePercentile(max_abs_jerk_proxy_samples, 99.0);
        out.rms_ddq_p95 = ComputePercentile(rms_ddq_samples, 95.0);
        out.rms_ddq_p99 = ComputePercentile(rms_ddq_samples, 99.0);
        out.rms_jerk_proxy_p95 = ComputePercentile(rms_jerk_proxy_samples, 95.0);
        out.rms_jerk_proxy_p99 = ComputePercentile(rms_jerk_proxy_samples, 99.0);
        out.ddq_peak_density_p95 = ComputePercentile(ddq_peak_density_samples, 95.0);
        out.ddq_peak_density_p99 = ComputePercentile(ddq_peak_density_samples, 99.0);
        out.jerk_sign_flip_density_p95 = ComputePercentile(jerk_sign_flip_density_samples, 95.0);
        out.jerk_sign_flip_density_p99 = ComputePercentile(jerk_sign_flip_density_samples, 99.0);
        out.critical_joint_reverse_density_p95 = ComputePercentile(critical_joint_reverse_density_samples, 95.0);
        out.critical_joint_reverse_density_p99 = ComputePercentile(critical_joint_reverse_density_samples, 99.0);
        out.internal_stop_density_p95 = ComputePercentile(internal_stop_density_samples, 95.0);
        out.internal_stop_density_p99 = ComputePercentile(internal_stop_density_samples, 99.0);
        out.tcp_v_lin_cv_mid_p95 = ComputePercentile(tcp_v_lin_cv_mid_samples, 95.0);
        out.tcp_v_lin_cv_mid_p99 = ComputePercentile(tcp_v_lin_cv_mid_samples, 99.0);
        out.tcp_v_lin_plateau_ratio_mid_p05 = ComputePercentile(tcp_v_lin_plateau_ratio_mid_samples, 5.0);
        out.tcp_v_lin_plateau_ratio_mid_p01 = ComputePercentile(tcp_v_lin_plateau_ratio_mid_samples, 1.0);
        return out;
    }
};

struct AuditBucketAggregate {
    AuditCounters counters{};
    SmoothnessAccumulator smoothness_acc{};
    std::map<std::string, int> failure_reasons;
};

struct AuditWorstSample {
    std::string test_name;
    std::string bucket_name;
    int sample_idx{-1};
    bool ok{false};
    std::string reason;
    double severity{0.0};
    double motion_span{0.0};
    double motion_ang{0.0};
    Eigen::VectorXd q_start_hw;
    Eigen::VectorXd q_goal_hw;
    Eigen::VectorXd pose_target;
    RobotArm::PlanReport rep{};
    SmoothnessMetrics sm{};
};

struct AuditSummary {
    std::string test_name;
    std::map<std::string, AuditBucketAggregate> buckets;
    std::vector<AuditWorstSample> worst_samples;
};

struct AuditDetailedCapture {
    bool valid{false};
    int sample_idx{-1};
    double severity{0.0};
    double motion_span{0.0};
    double motion_ang{0.0};
    Eigen::VectorXd q_start_hw;
    Eigen::VectorXd pose_target;
    RobotArm::PlanReport rep{};
    SmoothnessMetrics sm{};
    robot::TimeParameterizationResult time_result;
};

struct RandomDirectionBenchmarkSummary {
    std::string motion_type;
    std::string distance_label;
    double distance_m{0.0};
    AuditCounters counters{};
    SmoothnessMetrics smoothness{};
    double mean_total_time_s{0.0};
    double p95_total_time_s{0.0};
    double p99_total_time_s{0.0};
};

static std::string FormatVecCompact(const Eigen::VectorXd& v) {
    if (v.size() == 0) return "";
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(6);
    for (int i = 0; i < v.size(); ++i) {
        if (i > 0) oss << " ";
        oss << v[i];
    }
    return oss.str();
}

static std::string ClassifyMarginBucket(double min_q_margin) {
    if (!std::isfinite(min_q_margin)) return "margin_na";
    if (min_q_margin < 0.20) return "margin_tight";
    if (min_q_margin < 0.50) return "margin_guard";
    return "margin_roomy";
}

static std::string ClassifySigmaBucket(double min_sigma) {
    if (!std::isfinite(min_sigma)) return "sigma_na";
    if (min_sigma < 0.02) return "sigma_critical";
    if (min_sigma < 0.10) return "sigma_watch";
    return "sigma_ok";
}

static std::string ClassifySpanBucket(double motion_span) {
    if (!std::isfinite(motion_span)) return "span_na";
    if (motion_span < 0.15) return "span_small";
    if (motion_span < 0.60) return "span_medium";
    return "span_large";
}

static std::string MakeAuditBucketName(const RobotArm::PlanReport& rep, double motion_span) {
    return ClassifyMarginBucket(rep.min_q_margin) + "|" +
           ClassifySigmaBucket(rep.min_sigma) + "|" +
           ClassifySpanBucket(motion_span);
}

static bool IsOrientationDominantShortAuditSample(double motion_span, double motion_ang) {
    return motion_span > 1e-9 &&
           motion_span <= 0.02 &&
           motion_ang >= 0.02 &&
           (motion_ang / motion_span) >= 1.5;
}

enum class MoveLMotionClass {
    TranslationDominant,
    OrientationDominantShort,
};

static MoveLMotionClass ClassifyMoveLMotionClass(double motion_span, double motion_ang) {
    return IsOrientationDominantShortAuditSample(motion_span, motion_ang)
               ? MoveLMotionClass::OrientationDominantShort
               : MoveLMotionClass::TranslationDominant;
}

static const char* MoveLMotionClassLabel(MoveLMotionClass cls) {
    switch (cls) {
        case MoveLMotionClass::TranslationDominant:
            return "translation_dominant";
        case MoveLMotionClass::OrientationDominantShort:
            return "orientation_dominant_short";
    }
    return "unknown";
}

struct MoveLMonotonicGateConfig {
    bool enabled{true};
    bool log{false};
    bool hard_fail{false};
    std::vector<int> critical_joints{3};  // default: J4 (0-based index)
    double sample_dt_s{0.004};
    double min_net_motion_rad{2e-3};
    double sign_eps_rad{1e-6};
    int min_active_steps{16};
    int max_sign_reversals{6};
    int max_opposite_sign_steps{120};
    double max_opposite_ratio{0.70};
};

struct MoveLMonotonicJointStat {
    int joint_index_1based{0};
    double net_motion_rad{0.0};
    int active_steps{0};
    int opposite_sign_steps{0};
    int allowed_opposite_steps{0};
    double opposite_ratio{0.0};
    int sign_reversals{0};
};

struct MoveLMonotonicGateResult {
    bool pass{true};
    std::string reason{"ok"};
    std::vector<MoveLMonotonicJointStat> joint_stats;
};

static std::vector<int> ParseCriticalJointListEnv(const char* key, const std::vector<int>& fallback) {
    const char* raw = getenv_cstr(key);
    if (raw == nullptr) {
        return fallback;
    }

    std::string s(raw);
    for (char& ch : s) {
        if (ch == ',' || ch == ';' || ch == '|' || ch == '/') {
            ch = ' ';
        }
    }

    std::istringstream iss(s);
    std::vector<int> joints;
    int token = 0;
    while (iss >> token) {
        int idx = token;
        if (idx >= 1 && idx <= 6) {
            idx -= 1;  // user-friendly J1..J6
        }
        if (idx >= 0 && idx < 6) {
            joints.push_back(idx);
        }
    }
    if (joints.empty()) {
        return fallback;
    }
    std::sort(joints.begin(), joints.end());
    joints.erase(std::unique(joints.begin(), joints.end()), joints.end());
    return joints;
}

static MoveLMonotonicGateConfig BuildMoveLMonotonicGateConfig() {
    MoveLMonotonicGateConfig cfg;
    cfg.enabled = getenv_bool("SIMDIAG_MOVEL_MONOTONIC_GATE_ENABLE", cfg.enabled);
    cfg.log = getenv_bool("SIMDIAG_MOVEL_MONOTONIC_GATE_LOG", cfg.log);
    cfg.hard_fail = getenv_bool("SIMDIAG_MOVEL_MONOTONIC_GATE_HARD_FAIL", cfg.hard_fail);
    cfg.sample_dt_s =
        std::max(5e-4, getenv_double("SIMDIAG_MOVEL_MONOTONIC_GATE_SAMPLE_DT_S", cfg.sample_dt_s));
    cfg.min_net_motion_rad =
        std::max(1e-6, getenv_double("SIMDIAG_MOVEL_MONOTONIC_GATE_MIN_NET_MOTION_RAD", cfg.min_net_motion_rad));
    cfg.sign_eps_rad =
        std::max(1e-9, getenv_double("SIMDIAG_MOVEL_MONOTONIC_GATE_SIGN_EPS_RAD", cfg.sign_eps_rad));
    cfg.min_active_steps =
        std::max(1, getenv_int("SIMDIAG_MOVEL_MONOTONIC_GATE_MIN_ACTIVE_STEPS", cfg.min_active_steps));
    cfg.max_sign_reversals =
        std::max(0, getenv_int("SIMDIAG_MOVEL_MONOTONIC_GATE_MAX_REVERSALS", cfg.max_sign_reversals));
    cfg.max_opposite_sign_steps =
        std::max(0, getenv_int("SIMDIAG_MOVEL_MONOTONIC_GATE_MAX_OPPOSITE_STEPS", cfg.max_opposite_sign_steps));
    cfg.max_opposite_ratio =
        std::max(0.0,
                 std::min(1.0,
                          getenv_double("SIMDIAG_MOVEL_MONOTONIC_GATE_MAX_OPPOSITE_RATIO",
                                        cfg.max_opposite_ratio)));
    cfg.critical_joints = ParseCriticalJointListEnv("SIMDIAG_MOVEL_MONOTONIC_GATE_JOINTS",
                                                    cfg.critical_joints);
    return cfg;
}

static std::string FormatMonotonicGateFailureReason(const MoveLMonotonicGateResult& gate) {
    std::ostringstream oss;
    oss << "translation_movel_monotonicity_gate_failed";
    if (!gate.joint_stats.empty()) {
        oss << " [";
        for (std::size_t i = 0; i < gate.joint_stats.size(); ++i) {
            const MoveLMonotonicJointStat& js = gate.joint_stats[i];
            if (i > 0) oss << ";";
            oss << "J" << js.joint_index_1based
                << ":rev=" << js.sign_reversals
                << ",opp=" << js.opposite_sign_steps
                << "/" << js.active_steps
                << ",lim=" << js.allowed_opposite_steps
                << ",ratio=" << js.opposite_ratio;
        }
        oss << "]";
    }
    return oss.str();
}

static std::string FormatJointList1Based(const std::vector<int>& joints) {
    if (joints.empty()) {
        return "[]";
    }
    std::ostringstream oss;
    oss << "[";
    for (std::size_t i = 0; i < joints.size(); ++i) {
        if (i > 0) oss << ",";
        oss << "J" << (joints[i] + 1);
    }
    oss << "]";
    return oss.str();
}

static double ComputeAuditSeverity(bool ok,
                                   const RobotArm::PlanReport& rep,
                                   const SmoothnessMetrics* sm,
                                   double motion_span = 0.0,
                                   double motion_ang = 0.0) {
    if (!ok) {
        return 1e6 + 1000.0 * rep.max_line_dev_m + 1000.0 * rep.max_rot_err_rad;
    }
    if (sm == nullptr) return 0.0;
    const bool orientation_dominant = IsOrientationDominantShortAuditSample(motion_span, motion_ang);
    const double tcp_cv_weight = orientation_dominant ? 2.0 : 8.0;
    const double tcp_plateau_weight = orientation_dominant ? 0.5 : 2.0;
    return sm->max_abs_ddq +
           0.15 * sm->max_abs_jerk_proxy +
           2.0 * sm->rms_ddq +
           0.15 * sm->rms_jerk_proxy +
           0.05 * sm->ddq_peak_density +
           0.05 * sm->jerk_sign_flip_density +
           0.10 * sm->critical_joint_reverse_density +
           1.50 * sm->internal_stop_density +
           tcp_cv_weight * sm->tcp_v_lin_cv_mid +
           tcp_plateau_weight * (1.0 - sm->tcp_v_lin_plateau_ratio_mid);
}

static void RecordAuditSample(AuditSummary* summary,
                              const std::string& bucket_name,
                              int sample_idx,
                              bool ok,
                              const std::string& reason,
                              double motion_span,
                              double motion_ang,
                              const Eigen::VectorXd& q_start_hw,
                              const Eigen::VectorXd& q_goal_hw,
                              const Eigen::VectorXd& pose_target,
                              const RobotArm::PlanReport& rep,
                              const SmoothnessMetrics* sm) {
    if (summary == nullptr) return;

    AuditBucketAggregate& bucket = summary->buckets[bucket_name];
    bucket.counters.attempted++;
    if (ok) {
        bucket.counters.total++;
        bucket.counters.pass++;
        if (sm != nullptr) {
            bucket.smoothness_acc.Add(*sm);
        }
    } else {
        bucket.counters.total++;
        bucket.counters.fail++;
        bucket.failure_reasons[reason]++;
    }

    AuditWorstSample sample;
    sample.test_name = summary->test_name;
    sample.bucket_name = bucket_name;
    sample.sample_idx = sample_idx;
    sample.ok = ok;
    sample.reason = reason;
    sample.motion_span = motion_span;
    sample.motion_ang = motion_ang;
    sample.q_start_hw = q_start_hw;
    sample.q_goal_hw = q_goal_hw;
    sample.pose_target = pose_target;
    sample.rep = rep;
    if (sm != nullptr) sample.sm = *sm;
    sample.severity = ComputeAuditSeverity(ok, rep, sm, motion_span, motion_ang);

    summary->worst_samples.push_back(sample);
    std::sort(summary->worst_samples.begin(), summary->worst_samples.end(),
              [](const AuditWorstSample& a, const AuditWorstSample& b) {
                  return a.severity > b.severity;
              });
    constexpr std::size_t kMaxWorstSamples = 20;
    if (summary->worst_samples.size() > kMaxWorstSamples) {
        summary->worst_samples.resize(kMaxWorstSamples);
    }
}

static std::string DeriveAuditDetailPath(const std::string& csv_path, const std::string& suffix) {
    if (csv_path.empty()) return "";
    const std::filesystem::path p(csv_path);
    const std::string stem = p.stem().string();
    const std::string ext = p.has_extension() ? p.extension().string() : std::string(".csv");
    return (p.parent_path() / (stem + suffix + ext)).string();
}

static std::string FormatDistanceLabel(double distance_m) {
    const double cm = distance_m * 100.0;
    if (std::abs(cm - std::round(cm)) < 1e-9) {
        std::ostringstream oss;
        oss << static_cast<int>(std::llround(cm)) << "cm";
        return oss.str();
    }
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(1) << cm << "cm";
    return oss.str();
}

static Eigen::Vector3d SampleUnitDirection(std::mt19937& rng) {
    std::normal_distribution<double> gauss01(0.0, 1.0);
    Eigen::Vector3d dir(gauss01(rng), gauss01(rng), gauss01(rng));
    const double norm = dir.norm();
    if (!(norm > 1e-9)) {
        return Eigen::Vector3d::UnitX();
    }
    return dir / norm;
}

static void AppendRandomDirectionBenchmarkSummaryRow(const std::string& path,
                                                     const RandomDirectionBenchmarkSummary& row) {
    if (path.empty()) return;
    const bool need_header = !std::filesystem::exists(path) || std::filesystem::file_size(path) == 0;
    std::ofstream ofs(path, std::ios::app);
    if (!ofs.is_open()) {
        std::cerr << "[SimDiag][WARN] failed to append random-direction benchmark CSV: " << path << "\n";
        return;
    }
    if (need_header) {
        ofs << "motion_type,distance_label,distance_m,attempted,skipped,total,pass,fail,mean_total_time_s,p95_total_time_s,p99_total_time_s,"
            << "max_abs_dq,p99_abs_dq,max_abs_ddq,p99_abs_ddq,max_abs_jerk_proxy,p99_abs_jerk_proxy,"
            << "ddq_peak_density,p99_ddq_peak_density,jerk_sign_flip_density,p99_jerk_flip_density,"
            << "critical_joint_reverse_density,p99_critical_joint_reverse_density,internal_stop_density,p99_internal_stop_density,"
            << "tcp_v_lin_cv_mid,p99_tcp_v_lin_cv_mid,tcp_v_lin_plateau_ratio_mid,p05_tcp_v_lin_plateau_ratio_mid\n";
    }
    ofs << CsvEscape(row.motion_type) << ","
        << CsvEscape(row.distance_label) << ","
        << row.distance_m << ","
        << row.counters.attempted << ","
        << row.counters.skipped << ","
        << row.counters.total << ","
        << row.counters.pass << ","
        << row.counters.fail << ","
        << row.mean_total_time_s << ","
        << row.p95_total_time_s << ","
        << row.p99_total_time_s << ","
        << row.smoothness.max_abs_dq << ","
        << row.smoothness.max_abs_dq_p99 << ","
        << row.smoothness.max_abs_ddq << ","
        << row.smoothness.max_abs_ddq_p99 << ","
        << row.smoothness.max_abs_jerk_proxy << ","
        << row.smoothness.max_abs_jerk_proxy_p99 << ","
        << row.smoothness.ddq_peak_density << ","
        << row.smoothness.ddq_peak_density_p99 << ","
        << row.smoothness.jerk_sign_flip_density << ","
        << row.smoothness.jerk_sign_flip_density_p99 << ","
        << row.smoothness.critical_joint_reverse_density << ","
        << row.smoothness.critical_joint_reverse_density_p99 << ","
        << row.smoothness.internal_stop_density << ","
        << row.smoothness.internal_stop_density_p99 << ","
        << row.smoothness.tcp_v_lin_cv_mid << ","
        << row.smoothness.tcp_v_lin_cv_mid_p99 << ","
        << row.smoothness.tcp_v_lin_plateau_ratio_mid << ","
        << row.smoothness.tcp_v_lin_plateau_ratio_mid_p05 << "\n";
}

static void WriteAuditBucketCsv(const std::string& path, const AuditSummary& summary) {
    if (path.empty()) return;
    std::ofstream ofs(path);
    if (!ofs.is_open()) {
        std::cerr << "[SimDiag][WARN] failed to open audit bucket CSV: " << path << "\n";
        return;
    }
    ofs << "test_name,bucket_name,attempted,total,pass,fail,max_abs_dq,max_abs_ddq,max_abs_jerk_proxy,rms_ddq,rms_jerk_proxy,ddq_peak_density,jerk_sign_flip_density,critical_joint_reverse_density,internal_stop_density,tcp_v_lin_cv_mid,tcp_v_lin_plateau_ratio_mid,p95_abs_ddq,p99_abs_ddq,p95_abs_jerk_proxy,p99_abs_jerk_proxy,p95_ddq_peak_density,p99_ddq_peak_density,p95_jerk_flip_density,p99_jerk_flip_density,p95_critical_joint_reverse_density,p99_critical_joint_reverse_density,p95_internal_stop_density,p99_internal_stop_density,p95_tcp_v_lin_cv_mid,p99_tcp_v_lin_cv_mid,p05_tcp_v_lin_plateau_ratio_mid,p01_tcp_v_lin_plateau_ratio_mid,failure_reasons\n";
    for (const auto& [bucket_name, agg] : summary.buckets) {
        const SmoothnessMetrics sm = agg.smoothness_acc.Finalize();
        std::ostringstream reasons;
        bool first = true;
        for (const auto& [reason, count] : agg.failure_reasons) {
            if (!first) reasons << ";";
            first = false;
            reasons << reason << ":" << count;
        }
        ofs << CsvEscape(summary.test_name) << ","
            << CsvEscape(bucket_name) << ","
            << agg.counters.attempted << ","
            << agg.counters.total << ","
            << agg.counters.pass << ","
            << agg.counters.fail << ","
            << sm.max_abs_dq << ","
            << sm.max_abs_ddq << ","
            << sm.max_abs_jerk_proxy << ","
            << sm.rms_ddq << ","
            << sm.rms_jerk_proxy << ","
            << sm.ddq_peak_density << ","
            << sm.jerk_sign_flip_density << ","
            << sm.critical_joint_reverse_density << ","
            << sm.internal_stop_density << ","
            << sm.tcp_v_lin_cv_mid << ","
            << sm.tcp_v_lin_plateau_ratio_mid << ","
            << sm.max_abs_ddq_p95 << ","
            << sm.max_abs_ddq_p99 << ","
            << sm.max_abs_jerk_proxy_p95 << ","
            << sm.max_abs_jerk_proxy_p99 << ","
            << sm.ddq_peak_density_p95 << ","
            << sm.ddq_peak_density_p99 << ","
            << sm.jerk_sign_flip_density_p95 << ","
            << sm.jerk_sign_flip_density_p99 << ","
            << sm.critical_joint_reverse_density_p95 << ","
            << sm.critical_joint_reverse_density_p99 << ","
            << sm.internal_stop_density_p95 << ","
            << sm.internal_stop_density_p99 << ","
            << sm.tcp_v_lin_cv_mid_p95 << ","
            << sm.tcp_v_lin_cv_mid_p99 << ","
            << sm.tcp_v_lin_plateau_ratio_mid_p05 << ","
            << sm.tcp_v_lin_plateau_ratio_mid_p01 << ","
            << CsvEscape(reasons.str()) << "\n";
    }
}

static void WriteAuditWorstSamplesCsv(const std::string& path, const AuditSummary& summary) {
    if (path.empty()) return;
    std::ofstream ofs(path);
    if (!ofs.is_open()) {
        std::cerr << "[SimDiag][WARN] failed to open audit worst-sample CSV: " << path << "\n";
        return;
    }
    ofs << "test_name,bucket_name,sample_idx,ok,reason,severity,motion_span,motion_ang,max_v_ratio,max_a_ratio,max_j_ratio,min_sigma,min_q_margin,max_line_dev_m,max_rot_err_rad,max_abs_dq,max_abs_ddq,max_abs_jerk_proxy,rms_ddq,rms_jerk_proxy,ddq_peak_density,jerk_sign_flip_density,critical_joint_reverse_density,internal_stop_density,tcp_v_lin_cv_mid,tcp_v_lin_plateau_ratio_mid,q_start_hw,q_goal_hw,pose_target\n";
    for (const AuditWorstSample& sample : summary.worst_samples) {
        ofs << CsvEscape(sample.test_name) << ","
            << CsvEscape(sample.bucket_name) << ","
            << sample.sample_idx << ","
            << (sample.ok ? 1 : 0) << ","
            << CsvEscape(sample.reason) << ","
            << sample.severity << ","
            << sample.motion_span << ","
            << sample.motion_ang << ","
            << sample.rep.max_v_ratio << ","
            << sample.rep.max_a_ratio << ","
            << sample.rep.max_j_ratio << ","
            << sample.rep.min_sigma << ","
            << sample.rep.min_q_margin << ","
            << sample.rep.max_line_dev_m << ","
            << sample.rep.max_rot_err_rad << ","
            << sample.sm.max_abs_dq << ","
            << sample.sm.max_abs_ddq << ","
            << sample.sm.max_abs_jerk_proxy << ","
            << sample.sm.rms_ddq << ","
            << sample.sm.rms_jerk_proxy << ","
            << sample.sm.ddq_peak_density << ","
            << sample.sm.jerk_sign_flip_density << ","
            << sample.sm.critical_joint_reverse_density << ","
            << sample.sm.internal_stop_density << ","
            << sample.sm.tcp_v_lin_cv_mid << ","
            << sample.sm.tcp_v_lin_plateau_ratio_mid << ","
            << CsvEscape(FormatVecCompact(sample.q_start_hw)) << ","
            << CsvEscape(FormatVecCompact(sample.q_goal_hw)) << ","
            << CsvEscape(FormatVecCompact(sample.pose_target)) << "\n";
    }
}

static void PrintAuditBucketSummary(const AuditSummary& summary) {
    std::vector<std::pair<std::string, double>> ranked;
    ranked.reserve(summary.buckets.size());
    for (const auto& [bucket_name, agg] : summary.buckets) {
        const SmoothnessMetrics sm = agg.smoothness_acc.Finalize();
        const double score = 10000.0 * static_cast<double>(agg.counters.fail) +
                             sm.max_abs_ddq_p99 +
                             0.10 * sm.max_abs_jerk_proxy_p99 +
                             0.05 * sm.ddq_peak_density_p99 +
                             0.05 * sm.jerk_sign_flip_density_p99 +
                             0.10 * sm.critical_joint_reverse_density_p99 +
                             1.50 * sm.internal_stop_density_p99 +
                             6.0 * sm.tcp_v_lin_cv_mid_p99 +
                             1.5 * (1.0 - sm.tcp_v_lin_plateau_ratio_mid_p05);
        ranked.emplace_back(bucket_name, score);
    }
    std::sort(ranked.begin(), ranked.end(),
              [](const auto& a, const auto& b) { return a.second > b.second; });
    const std::size_t limit = std::min<std::size_t>(ranked.size(), 5);
    for (std::size_t i = 0; i < limit; ++i) {
        const auto it = summary.buckets.find(ranked[i].first);
        if (it == summary.buckets.end()) continue;
        const AuditBucketAggregate& agg = it->second;
        const SmoothnessMetrics sm = agg.smoothness_acc.Finalize();
        std::cout << "[SimDiag][" << summary.test_name << "][BUCKET] name=" << ranked[i].first
                  << " attempted=" << agg.counters.attempted
                  << " pass=" << agg.counters.pass
                  << " fail=" << agg.counters.fail
                  << " p99_abs_ddq=" << sm.max_abs_ddq_p99
                  << " p99_abs_jerk_proxy=" << sm.max_abs_jerk_proxy_p99
                  << " p99_ddq_peak_density=" << sm.ddq_peak_density_p99
                  << " p99_jerk_flip_density=" << sm.jerk_sign_flip_density_p99
                  << " p99_critical_joint_reverse_density=" << sm.critical_joint_reverse_density_p99
                  << " p99_internal_stop_density=" << sm.internal_stop_density_p99
                  << " p99_tcp_v_lin_cv_mid=" << sm.tcp_v_lin_cv_mid_p99
                  << " p05_tcp_v_lin_plateau_ratio_mid=" << sm.tcp_v_lin_plateau_ratio_mid_p05
                  << "\n";
    }
}

static bool WriteTimeResultSamplesCsv(RobotArm& arm,
                                      const std::string& path,
                                      const robot::TimeParameterizationResult& time_result,
                                      double sample_dt_s) {
    if (path.empty() || !time_result.ok) return false;
    std::vector<robot::TimedJointTrajectoryPoint> samples;
    std::string sample_error;
    if (!arm.SampleTrajectory(time_result.trajectory, sample_dt_s, &samples, &sample_error)) {
        std::cerr << "[SimDiag][WARN] failed to sample diagnostic trajectory: " << sample_error << "\n";
        return false;
    }

    std::ofstream ofs(path);
    if (!ofs.is_open()) {
        std::cerr << "[SimDiag][WARN] failed to open diagnostic sample CSV: " << path << "\n";
        return false;
    }
    ofs << "t";
    for (int j = 0; j < 6; ++j) ofs << ",q" << j;
    for (int j = 0; j < 6; ++j) ofs << ",dq" << j;
    for (int j = 0; j < 6; ++j) ofs << ",ddq" << j;
    for (int j = 0; j < 6; ++j) ofs << ",jerk" << j;
    for (int j = 0; j < 6; ++j) ofs << ",tcp_pose" << j;
    ofs << ",tcp_v_lin,tcp_v_rot";
    ofs << "\n";

    Eigen::VectorXd prev_ddq;
    pinocchio::SE3 prev_tcp = pinocchio::SE3::Identity();
    double prev_t = 0.0;
    bool have_prev_tcp = false;
    for (std::size_t i = 0; i < samples.size(); ++i) {
        ofs << samples[i].time_from_start_s;
        for (int j = 0; j < 6; ++j) ofs << "," << samples[i].q_model.v[j];
        for (int j = 0; j < 6; ++j) ofs << "," << samples[i].dq_model[j];
        for (int j = 0; j < 6; ++j) ofs << "," << samples[i].ddq_model[j];

        Eigen::VectorXd jerk = Eigen::VectorXd::Zero(samples[i].ddq_model.size());
        if (i > 0) {
            const double dt = std::max(1e-6, samples[i].time_from_start_s - samples[i - 1].time_from_start_s);
            jerk = (samples[i].ddq_model - prev_ddq) / dt;
        }
        for (int j = 0; j < 6; ++j) ofs << "," << jerk[j];
        const Eigen::VectorXd q_hw = arm.ModelToHw(samples[i].q_model.v);
        const pinocchio::SE3 tcp = arm.fkTool(samples[i].q_model.v);
        const Eigen::VectorXd tcp_pose = arm.Where_Is_Tool(q_hw);
        for (int j = 0; j < 6; ++j) ofs << "," << tcp_pose[j];
        double tcp_v_lin = 0.0;
        double tcp_v_rot = 0.0;
        if (have_prev_tcp) {
            const double dt = std::max(1e-6, samples[i].time_from_start_s - prev_t);
            tcp_v_lin = (tcp.translation() - prev_tcp.translation()).norm() / dt;
            tcp_v_rot = pinocchio::log3(prev_tcp.rotation().transpose() * tcp.rotation()).norm() / dt;
        }
        ofs << "," << tcp_v_lin << "," << tcp_v_rot;
        ofs << "\n";
        prev_ddq = samples[i].ddq_model;
        prev_tcp = tcp;
        prev_t = samples[i].time_from_start_s;
        have_prev_tcp = true;
    }
    return true;
}

static bool WriteRuckigSegmentDiagnosticsCsv(const std::string& path,
                                             const robot::TimeParameterizationResult& time_result) {
    if (path.empty() || !time_result.ok ||
        time_result.trajectory.backend != robot::TimeParameterizationBackend::Ruckig) {
        return false;
    }
    const auto& trajectory = time_result.trajectory;
    if (trajectory.ruckig_segments.size() + 1 != trajectory.points.size()) {
        return false;
    }

    std::ofstream ofs(path);
    if (!ofs.is_open()) {
        std::cerr << "[SimDiag][WARN] failed to open Ruckig segment CSV: " << path << "\n";
        return false;
    }
    ofs << "segment_idx,start_t,end_t,duration,start_q,end_q,start_dq,end_dq\n";
    for (std::size_t i = 0; i < trajectory.ruckig_segments.size(); ++i) {
        const auto& p0 = trajectory.points[i];
        const auto& p1 = trajectory.points[i + 1];
        ofs << i << ","
            << p0.time_from_start_s << ","
            << p1.time_from_start_s << ","
            << (p1.time_from_start_s - p0.time_from_start_s) << ","
            << CsvEscape(FormatVecCompact(p0.q_model.v)) << ","
            << CsvEscape(FormatVecCompact(p1.q_model.v)) << ","
            << CsvEscape(FormatVecCompact(p0.dq_model)) << ","
            << CsvEscape(FormatVecCompact(p1.dq_model)) << "\n";
    }
    return true;
}

static bool WriteKnotDiagnosticsCsv(const std::string& path,
                                    const robot::TimeParameterizationResult& time_result) {
    if (path.empty() || !time_result.ok || time_result.debug_knot_q_model.empty()) {
        return false;
    }
    const std::size_t knot_count = time_result.debug_knot_q_model.size();
    const bool have_dq = time_result.debug_knot_dq_model.size() == knot_count;
    const bool have_ddq = time_result.debug_knot_ddq_model.size() == knot_count;
    const bool have_seg_dt =
        knot_count >= 1 && time_result.debug_segment_durations_s.size() + 1 == knot_count;

    std::ofstream ofs(path);
    if (!ofs.is_open()) {
        std::cerr << "[SimDiag][WARN] failed to open knot diagnostic CSV: " << path << "\n";
        return false;
    }

    ofs << "knot_idx,time_from_start_s,segment_duration_to_next_s,selected_velocity_scale";
    for (int j = 0; j < 6; ++j) ofs << ",q" << j;
    for (int j = 0; j < 6; ++j) ofs << ",dq" << j;
    for (int j = 0; j < 6; ++j) ofs << ",ddq" << j;
    ofs << "\n";

    double t_accum = 0.0;
    for (std::size_t i = 0; i < knot_count; ++i) {
        const double segment_dt =
            (have_seg_dt && i + 1 < knot_count) ? time_result.debug_segment_durations_s[i] : 0.0;
        ofs << i << ","
            << t_accum << ","
            << segment_dt << ","
            << time_result.debug_selected_velocity_scale;
        const Eigen::VectorXd& q = time_result.debug_knot_q_model[i].v;
        for (int j = 0; j < 6; ++j) ofs << "," << q[j];
        for (int j = 0; j < 6; ++j) {
            const double v = have_dq ? time_result.debug_knot_dq_model[i][j] : 0.0;
            ofs << "," << v;
        }
        for (int j = 0; j < 6; ++j) {
            const double a = have_ddq ? time_result.debug_knot_ddq_model[i][j] : 0.0;
            ofs << "," << a;
        }
        ofs << "\n";
        t_accum += segment_dt;
    }
    return true;
}

static bool WriteSegmentShapeDiagnosticsCsv(RobotArm& arm,
                                            const std::string& path,
                                            const robot::TimeParameterizationResult& time_result) {
    if (path.empty() || !time_result.ok || time_result.trajectory.points.size() < 2) {
        return false;
    }

    std::ofstream ofs(path);
    if (!ofs.is_open()) {
        std::cerr << "[SimDiag][WARN] failed to open segment shape CSV: " << path << "\n";
        return false;
    }

    ofs << "segment_idx,start_t,end_t,duration";
    for (int j = 0; j < 6; ++j) ofs << ",dq" << j << "_zero_cross";
    for (int j = 0; j < 6; ++j) ofs << ",dq" << j << "_min";
    for (int j = 0; j < 6; ++j) ofs << ",dq" << j << "_max";
    ofs << "\n";

    for (std::size_t seg = 1; seg < time_result.trajectory.points.size(); ++seg) {
        const auto& p0 = time_result.trajectory.points[seg - 1];
        const auto& p1 = time_result.trajectory.points[seg];
        const double t0 = p0.time_from_start_s;
        const double t1 = p1.time_from_start_s;
        const double T = std::max(1e-9, t1 - t0);
        const int inner_samples = std::max(8, static_cast<int>(std::ceil(T / 0.002)));
        std::array<int, 6> zero_cross{};
        std::array<double, 6> dq_min{};
        std::array<double, 6> dq_max{};
        std::array<int, 6> prev_sign{};
        dq_min.fill(std::numeric_limits<double>::infinity());
        dq_max.fill(-std::numeric_limits<double>::infinity());
        prev_sign.fill(0);

        for (int sample = 0; sample <= inner_samples; ++sample) {
            const double alpha = static_cast<double>(sample) / static_cast<double>(inner_samples);
            const double t = (sample == inner_samples) ? t1 : (t0 + alpha * T);
            robot::TimedJointTrajectoryPoint pt;
            std::string eval_error;
            if (!arm.Debug_EvaluateTrajectoryAt(time_result.trajectory, t, &pt, &eval_error)) {
                std::cerr << "[SimDiag][WARN] failed to evaluate segment diagnostic at t=" << t
                          << " reason=" << eval_error << "\n";
                return false;
            }
            for (int j = 0; j < 6; ++j) {
                const double v = pt.dq_model[j];
                dq_min[j] = std::min(dq_min[j], v);
                dq_max[j] = std::max(dq_max[j], v);
                const int sign = (std::abs(v) < 1e-10) ? 0 : (v > 0.0 ? 1 : -1);
                if (sign != 0 && prev_sign[j] != 0 && sign != prev_sign[j]) {
                    zero_cross[j]++;
                }
                if (sign != 0) {
                    prev_sign[j] = sign;
                }
            }
        }

        ofs << (seg - 1) << "," << t0 << "," << t1 << "," << T;
        for (int j = 0; j < 6; ++j) ofs << "," << zero_cross[j];
        for (int j = 0; j < 6; ++j) ofs << "," << dq_min[j];
        for (int j = 0; j < 6; ++j) ofs << "," << dq_max[j];
        ofs << "\n";
    }
    return true;
}

static Eigen::VectorXd SampleMoveJMidpoint(std::mt19937& rng,
                                           const Eigen::VectorXd& q0,
                                           const Eigen::VectorXd& q1,
                                           const Eigen::VectorXd& qlo,
                                           const Eigen::VectorXd& qhi) {
    std::uniform_real_distribution<double> alpha_unif(0.25, 0.75);
    std::normal_distribution<double> gauss01(0.0, 1.0);
    const double alpha = alpha_unif(rng);
    Eigen::VectorXd qmid = (1.0 - alpha) * q0 + alpha * q1;
    for (int i = 0; i < qmid.size(); ++i) {
        const double delta = q1[i] - q0[i];
        const double sigma = std::max(0.05, 0.20 * std::abs(delta));
        const double perturb = std::max(-0.30, std::min(0.30, sigma * gauss01(rng)));
        qmid[i] = std::min(std::max(qmid[i] + perturb, qlo[i]), qhi[i]);
    }
    return qmid;
}

static void AppendCsvRow(const std::string& path,
                         const std::string& case_name,
                         const std::string& test_name,
                         const RobotArm::PlanReport& rep,
                         const SmoothnessMetrics* smoothness = nullptr,
                         const AuditCounters* counters = nullptr) {
    if (path.empty()) return;

    static const char* kCsvHeader =
        "case_name,test_name,time_backend,ok,reason,N,dt,T_total,max_v_ratio,max_a_ratio,max_j_ratio,min_sigma,min_q_margin,max_line_dev_m,max_rot_err_rad,max_abs_dq,max_abs_ddq,max_abs_jerk_proxy,rms_ddq,rms_jerk_proxy,ddq_peak_density,jerk_sign_flip_density,critical_joint_reverse_density,internal_stop_density,tcp_v_lin_cv_mid,tcp_v_lin_plateau_ratio_mid,max_abs_dq_p95,max_abs_dq_p99,max_abs_ddq_p95,max_abs_ddq_p99,max_abs_jerk_proxy_p95,max_abs_jerk_proxy_p99,rms_ddq_p95,rms_ddq_p99,rms_jerk_proxy_p95,rms_jerk_proxy_p99,ddq_peak_density_p95,ddq_peak_density_p99,jerk_sign_flip_density_p95,jerk_sign_flip_density_p99,critical_joint_reverse_density_p95,critical_joint_reverse_density_p99,internal_stop_density_p95,internal_stop_density_p99,tcp_v_lin_cv_mid_p95,tcp_v_lin_cv_mid_p99,tcp_v_lin_plateau_ratio_mid_p05,tcp_v_lin_plateau_ratio_mid_p01,attempted,skipped,total,pass,fail";

    bool need_header = false;
    bool schema_mismatch = false;
    {
        std::ifstream ifs(path);
        if (!ifs.good() || ifs.peek() == std::ifstream::traits_type::eof()) {
            need_header = true;
        } else {
            std::string existing_header;
            std::getline(ifs, existing_header);
            schema_mismatch = (existing_header != kCsvHeader);
        }
    }
    if (schema_mismatch) {
        std::cerr << "[SimDiag][WARN] CSV schema mismatch for " << path
                  << "; refusing to append. Use a fresh CSV path for p95/p99 audit output.\n";
        return;
    }

    std::ofstream ofs(path, std::ios::app);
    if (!ofs.is_open()) {
        std::cerr << "[SimDiag][WARN] failed to open CSV: " << path << "\n";
        return;
    }
    if (need_header) {
        ofs << kCsvHeader << "\n";
    }
    ofs << CsvEscape(case_name) << ","
        << CsvEscape(test_name) << ","
        << CsvEscape(rep.time_backend) << ","
        << (rep.ok ? 1 : 0) << ","
        << CsvEscape(rep.reason) << ","
        << rep.N << ","
        << rep.dt << ","
        << rep.T_total << ","
        << rep.max_v_ratio << ","
        << rep.max_a_ratio << ","
        << rep.max_j_ratio << ","
        << rep.min_sigma << ","
        << rep.min_q_margin << ","
        << rep.max_line_dev_m << ","
        << rep.max_rot_err_rad << ","
        << (smoothness ? smoothness->max_abs_dq : 0.0) << ","
        << (smoothness ? smoothness->max_abs_ddq : 0.0) << ","
        << (smoothness ? smoothness->max_abs_jerk_proxy : 0.0) << ","
        << (smoothness ? smoothness->rms_ddq : 0.0) << ","
        << (smoothness ? smoothness->rms_jerk_proxy : 0.0) << ","
        << (smoothness ? smoothness->ddq_peak_density : 0.0) << ","
        << (smoothness ? smoothness->jerk_sign_flip_density : 0.0) << ","
        << (smoothness ? smoothness->critical_joint_reverse_density : 0.0) << ","
        << (smoothness ? smoothness->internal_stop_density : 0.0) << ","
        << (smoothness ? smoothness->tcp_v_lin_cv_mid : 0.0) << ","
        << (smoothness ? smoothness->tcp_v_lin_plateau_ratio_mid : 0.0) << ","
        << (smoothness ? smoothness->max_abs_dq_p95 : 0.0) << ","
        << (smoothness ? smoothness->max_abs_dq_p99 : 0.0) << ","
        << (smoothness ? smoothness->max_abs_ddq_p95 : 0.0) << ","
        << (smoothness ? smoothness->max_abs_ddq_p99 : 0.0) << ","
        << (smoothness ? smoothness->max_abs_jerk_proxy_p95 : 0.0) << ","
        << (smoothness ? smoothness->max_abs_jerk_proxy_p99 : 0.0) << ","
        << (smoothness ? smoothness->rms_ddq_p95 : 0.0) << ","
        << (smoothness ? smoothness->rms_ddq_p99 : 0.0) << ","
        << (smoothness ? smoothness->rms_jerk_proxy_p95 : 0.0) << ","
        << (smoothness ? smoothness->rms_jerk_proxy_p99 : 0.0) << ","
        << (smoothness ? smoothness->ddq_peak_density_p95 : 0.0) << ","
        << (smoothness ? smoothness->ddq_peak_density_p99 : 0.0) << ","
        << (smoothness ? smoothness->jerk_sign_flip_density_p95 : 0.0) << ","
        << (smoothness ? smoothness->jerk_sign_flip_density_p99 : 0.0) << ","
        << (smoothness ? smoothness->critical_joint_reverse_density_p95 : 0.0) << ","
        << (smoothness ? smoothness->critical_joint_reverse_density_p99 : 0.0) << ","
        << (smoothness ? smoothness->internal_stop_density_p95 : 0.0) << ","
        << (smoothness ? smoothness->internal_stop_density_p99 : 0.0) << ","
        << (smoothness ? smoothness->tcp_v_lin_cv_mid_p95 : 0.0) << ","
        << (smoothness ? smoothness->tcp_v_lin_cv_mid_p99 : 0.0) << ","
        << (smoothness ? smoothness->tcp_v_lin_plateau_ratio_mid_p05 : 0.0) << ","
        << (smoothness ? smoothness->tcp_v_lin_plateau_ratio_mid_p01 : 0.0) << ","
        << (counters ? counters->attempted : 0) << ","
        << (counters ? counters->skipped : 0) << ","
        << (counters ? counters->total : 0) << ","
        << (counters ? counters->pass : 0) << ","
        << (counters ? counters->fail : 0) << "\n";
}

static std::string SanitizeFileStem(std::string value) {
    for (char& ch : value) {
        if (!(std::isalnum(static_cast<unsigned char>(ch)) || ch == '_' || ch == '-')) {
            ch = '_';
        }
    }
    return value;
}

static const char* IkTaskModeName(robot::IkTaskMode mode) {
    switch (mode) {
        case robot::IkTaskMode::PositionOnly:
            return "PositionOnly";
        case robot::IkTaskMode::HoldOrientation:
            return "HoldOrientation";
        case robot::IkTaskMode::Full6D:
        default:
            return "Full6D";
    }
}

static bool ParseOptionalMoveCIkModeFromEnv(robot::IkTaskMode* mode_out) {
    const char* value = getenv_cstr("SIMDIAG_MOVEC_IK_MODE");
    if (!value || mode_out == nullptr) {
        return false;
    }

    std::string mode = value;
    for (char& ch : mode) {
        ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    }

    if (mode == "auto" || mode == "default" || mode == "mixed") {
        return false;
    }
    if (mode == "position" || mode == "positiononly" || mode == "pos") {
        *mode_out = robot::IkTaskMode::PositionOnly;
        return true;
    }
    if (mode == "hold" || mode == "holdorientation") {
        *mode_out = robot::IkTaskMode::HoldOrientation;
        return true;
    }
    if (mode == "full" || mode == "full6d" || mode == "rigid6d") {
        *mode_out = robot::IkTaskMode::Full6D;
        return true;
    }

    std::cerr << "[SimDiag][WARN] unsupported SIMDIAG_MOVEC_IK_MODE=" << value
              << ", expected auto|position|hold|full\n";
    return false;
}

static void ExportTrajectoryTraceCsv(const std::string& dir_path,
                                     const std::string& case_name,
                                     const std::string& test_name,
                                     RobotArm& arm,
                                     const robot::TimeParameterizationResult& time_result,
                                     double sample_dt_s) {
    if (dir_path.empty() || !time_result.ok) return;

    std::error_code ec;
    std::filesystem::create_directories(dir_path, ec);
    std::string backend = "unknown";
    switch (time_result.trajectory.backend) {
        case robot::TimeParameterizationBackend::Quintic:
            backend = "quintic";
            break;
        case robot::TimeParameterizationBackend::Septic:
            backend = "septic";
            break;
        case robot::TimeParameterizationBackend::Ruckig:
            backend = "ruckig";
            break;
    }
    const std::filesystem::path path =
        std::filesystem::path(dir_path) /
        (SanitizeFileStem(case_name) + "__" + SanitizeFileStem(test_name) + "__" + SanitizeFileStem(backend) + ".csv");

    std::vector<robot::TimedJointTrajectoryPoint> samples;
    std::string sample_error;
    if (!arm.SampleTrajectory(time_result.trajectory, sample_dt_s, &samples, &sample_error)) {
        std::cerr << "[SimDiag][WARN] failed to sample trajectory for " << test_name << ": " << sample_error << "\n";
        return;
    }

    std::ofstream ofs(path);
    if (!ofs.is_open()) {
        std::cerr << "[SimDiag][WARN] failed to open trace CSV: " << path << "\n";
        return;
    }
    ofs << "t";
    for (int i = 0; i < 6; ++i) ofs << ",q_model" << i;
    for (int i = 0; i < 6; ++i) ofs << ",dq_model" << i;
    for (int i = 0; i < 6; ++i) ofs << ",ddq_model" << i;
    for (int i = 0; i < 6; ++i) ofs << ",q_hw" << i;
    for (int i = 0; i < 6; ++i) ofs << ",tcp_pose" << i;
    ofs << ",tcp_v_lin,tcp_v_rot";
    ofs << "\n";
    pinocchio::SE3 prev_tcp = pinocchio::SE3::Identity();
    double prev_t = 0.0;
    bool have_prev_tcp = false;
    for (const auto& pt : samples) {
        ofs << pt.time_from_start_s;
        for (int i = 0; i < 6; ++i) ofs << "," << pt.q_model.v[i];
        for (int i = 0; i < 6; ++i) ofs << "," << pt.dq_model[i];
        for (int i = 0; i < 6; ++i) ofs << "," << pt.ddq_model[i];
        const Eigen::VectorXd q_hw = arm.ModelToHw(pt.q_model.v);
        for (int i = 0; i < 6; ++i) ofs << "," << q_hw[i];
        const pinocchio::SE3 tcp = arm.fkTool(pt.q_model.v);
        const Eigen::VectorXd tcp_pose = arm.Where_Is_Tool(q_hw);
        for (int i = 0; i < 6; ++i) ofs << "," << tcp_pose[i];
        double tcp_v_lin = 0.0;
        double tcp_v_rot = 0.0;
        if (have_prev_tcp) {
            const double dt = std::max(1e-6, pt.time_from_start_s - prev_t);
            tcp_v_lin = (tcp.translation() - prev_tcp.translation()).norm() / dt;
            tcp_v_rot = pinocchio::log3(prev_tcp.rotation().transpose() * tcp.rotation()).norm() / dt;
        }
        ofs << "," << tcp_v_lin << "," << tcp_v_rot;
        ofs << "\n";
        prev_tcp = tcp;
        prev_t = pt.time_from_start_s;
        have_prev_tcp = true;
    }
}

static void ExportTrajectoryKnotCsv(const std::string& dir_path,
                                    const std::string& case_name,
                                    const std::string& test_name,
                                    const robot::TimeParameterizationResult& time_result) {
    if (dir_path.empty() || !time_result.ok || time_result.debug_knot_q_model.empty()) return;

    std::error_code ec;
    std::filesystem::create_directories(dir_path, ec);
    std::string backend = "unknown";
    switch (time_result.trajectory.backend) {
        case robot::TimeParameterizationBackend::Quintic:
            backend = "quintic";
            break;
        case robot::TimeParameterizationBackend::Septic:
            backend = "septic";
            break;
        case robot::TimeParameterizationBackend::Ruckig:
            backend = "ruckig";
            break;
    }
    const std::filesystem::path path =
        std::filesystem::path(dir_path) /
        (SanitizeFileStem(case_name) + "__" + SanitizeFileStem(test_name) + "__" +
         SanitizeFileStem(backend) + "__knots.csv");
    (void)WriteKnotDiagnosticsCsv(path.string(), time_result);
}

static void ExportTrajectorySegmentShapeCsv(const std::string& dir_path,
                                            const std::string& case_name,
                                            const std::string& test_name,
                                            RobotArm& arm,
                                            const robot::TimeParameterizationResult& time_result) {
    if (dir_path.empty() || !time_result.ok) return;

    std::error_code ec;
    std::filesystem::create_directories(dir_path, ec);
    std::string backend = "unknown";
    switch (time_result.trajectory.backend) {
        case robot::TimeParameterizationBackend::Quintic:
            backend = "quintic";
            break;
        case robot::TimeParameterizationBackend::Septic:
            backend = "septic";
            break;
        case robot::TimeParameterizationBackend::Ruckig:
            backend = "ruckig";
            break;
    }
    const std::filesystem::path path =
        std::filesystem::path(dir_path) /
        (SanitizeFileStem(case_name) + "__" + SanitizeFileStem(test_name) + "__" +
         SanitizeFileStem(backend) + "__segment_shape.csv");
    (void)WriteSegmentShapeDiagnosticsCsv(arm, path.string(), time_result);
}

struct RtReplayRow {
    double t{0.0};
    int step{0};
    int motion_active{0};
    std::array<double, 6> q_meas{};
    std::array<double, 6> q_plan{};
    std::array<double, 6> dq_plan{};
    std::array<double, 6> q_send{};
    std::array<double, 6> dq_out{};
    std::array<double, 6> ddq_out{};
    std::array<double, 6> jerk_out{};
};

static void FillArray6(const Eigen::VectorXd& v, std::array<double, 6>* out) {
    out->fill(std::numeric_limits<double>::quiet_NaN());
    if (v.size() != 6) return;
    for (int i = 0; i < 6; ++i) {
        (*out)[i] = v[i];
    }
}

static void WriteRtReplayCsv(const std::string& path,
                             const std::vector<RtReplayRow>& rows) {
    std::ofstream ofs(path);
    if (!ofs.is_open()) {
        std::cerr << "[SimDiag][WARN] failed to open RT replay CSV: " << path << "\n";
        return;
    }
    ofs << "step,t,motion_active";
    for (int i = 0; i < 6; ++i) ofs << ",q_meas" << i;
    for (int i = 0; i < 6; ++i) ofs << ",q_plan" << i;
    for (int i = 0; i < 6; ++i) ofs << ",dq_plan" << i;
    for (int i = 0; i < 6; ++i) ofs << ",q_send" << i;
    for (int i = 0; i < 6; ++i) ofs << ",dq_out" << i;
    for (int i = 0; i < 6; ++i) ofs << ",ddq_out" << i;
    for (int i = 0; i < 6; ++i) ofs << ",jerk_out" << i;
    ofs << "\n";
    for (const RtReplayRow& row : rows) {
        ofs << row.step << "," << row.t << "," << row.motion_active;
        for (int i = 0; i < 6; ++i) ofs << "," << row.q_meas[i];
        for (int i = 0; i < 6; ++i) ofs << "," << row.q_plan[i];
        for (int i = 0; i < 6; ++i) ofs << "," << row.dq_plan[i];
        for (int i = 0; i < 6; ++i) ofs << "," << row.q_send[i];
        for (int i = 0; i < 6; ++i) ofs << "," << row.dq_out[i];
        for (int i = 0; i < 6; ++i) ofs << "," << row.ddq_out[i];
        for (int i = 0; i < 6; ++i) ofs << "," << row.jerk_out[i];
        ofs << "\n";
    }
}

static bool RunRtReplayCase(RobotArm& arm,
                            const Config& cfg,
                            const std::string& case_name,
                            const std::function<bool()>& enqueue_fn,
                            const Eigen::VectorXd& q0,
                            const Eigen::VectorXd& vmax_hw,
                            const std::string& csv_path) {
    if (q0.size() != 6 || !q0.allFinite()) {
        std::cerr << "[SimDiag][RTReplay][" << case_name << "] invalid q0\n";
        return false;
    }

    arm.Reset_Position_Control(q0);
    arm.Update_Feedback(q0, cfg.dt);
    if (!enqueue_fn()) {
        std::cerr << "[SimDiag][RTReplay][" << case_name << "] enqueue failed\n";
        return false;
    }

    FakeServoPlant plant;
    plant.reset(q0);
    plant.setVmax(vmax_hw.size() == 6 ? vmax_hw : Eigen::VectorXd::Constant(6, 0.5));

    std::vector<RtReplayRow> rows;
    rows.reserve(static_cast<std::size_t>(cfg.max_steps));
    Eigen::VectorXd prev_dq = Eigen::VectorXd::Zero(6);
    Eigen::VectorXd prev_ddq = Eigen::VectorXd::Zero(6);
    bool seen_active = false;

    for (int step = 0; step < cfg.max_steps; ++step) {
        arm.Update_Feedback(plant.q(), cfg.dt);

        Eigen::VectorXd q_cmd;
        (void)arm.Step_Position_Control(q_cmd, cfg.dt);

        Eigen::VectorXd q_plan_hw;
        Eigen::VectorXd dq_plan_hw;
        Eigen::VectorXd q_send_hw;
        Eigen::VectorXd dq_out_hw;
        (void)arm.TryGet_Last_Planned_Hw(q_plan_hw);
        (void)arm.TryGet_Last_Planned_Dq_Hw(dq_plan_hw);
        (void)arm.TryGet_Last_Send_Hw(q_send_hw);
        (void)arm.TryGet_Last_Dq_Out_Hw(dq_out_hw);

        Eigen::VectorXd ddq = Eigen::VectorXd::Constant(6, std::numeric_limits<double>::quiet_NaN());
        Eigen::VectorXd jerk = Eigen::VectorXd::Constant(6, std::numeric_limits<double>::quiet_NaN());
        if (dq_out_hw.size() == 6 && dq_out_hw.allFinite()) {
            ddq = (dq_out_hw - prev_dq) / std::max(1e-9, cfg.dt);
            jerk = (ddq - prev_ddq) / std::max(1e-9, cfg.dt);
            prev_dq = dq_out_hw;
            prev_ddq = ddq;
        }

        RtReplayRow row;
        row.step = step;
        row.t = cfg.dt * static_cast<double>(step);
        row.motion_active = arm.Is_Motion_Active_Atomic() ? 1 : 0;
        FillArray6(plant.q(), &row.q_meas);
        FillArray6(q_plan_hw, &row.q_plan);
        FillArray6(dq_plan_hw, &row.dq_plan);
        FillArray6(q_send_hw, &row.q_send);
        FillArray6(dq_out_hw, &row.dq_out);
        FillArray6(ddq, &row.ddq_out);
        FillArray6(jerk, &row.jerk_out);
        rows.push_back(row);

        if (q_cmd.size() == 6 && q_cmd.allFinite()) {
            plant.stepFirstOrder(q_cmd, cfg.dt);
        }

        seen_active = seen_active || (row.motion_active != 0);
        const bool motion_done = seen_active && !arm.Is_Motion_Active_Atomic();
        const bool tracking_settled =
            q_send_hw.size() == 6 && q_send_hw.allFinite() &&
            (plant.q() - q_send_hw).cwiseAbs().maxCoeff() < 5e-4 &&
            dq_out_hw.size() == 6 && dq_out_hw.allFinite() &&
            dq_out_hw.cwiseAbs().maxCoeff() < 5e-3;
        if (motion_done && tracking_settled) {
            break;
        }
    }

    WriteRtReplayCsv(csv_path, rows);
    double max_abs_dq = 0.0;
    double max_abs_ddq = 0.0;
    double max_abs_jerk = 0.0;
    double max_track_err = 0.0;
    for (const RtReplayRow& row : rows) {
        for (int i = 0; i < 6; ++i) {
            if (std::isfinite(row.dq_out[i])) max_abs_dq = std::max(max_abs_dq, std::abs(row.dq_out[i]));
            if (std::isfinite(row.ddq_out[i])) max_abs_ddq = std::max(max_abs_ddq, std::abs(row.ddq_out[i]));
            if (std::isfinite(row.jerk_out[i])) max_abs_jerk = std::max(max_abs_jerk, std::abs(row.jerk_out[i]));
            if (std::isfinite(row.q_meas[i]) && std::isfinite(row.q_send[i])) {
                max_track_err = std::max(max_track_err, std::abs(row.q_meas[i] - row.q_send[i]));
            }
        }
    }
    std::cout << "[SimDiag][RTReplay][" << case_name << "] steps=" << rows.size()
              << " max_abs_dq=" << max_abs_dq
              << " max_abs_ddq=" << max_abs_ddq
              << " max_abs_jerk=" << max_abs_jerk
              << " max_track_err=" << max_track_err
              << " csv=" << csv_path << "\n";
    return true;
}

static void RunOfflineRtReplay(RobotArm& arm, const Config& cfg, const Case& cs) {
    if (!getenv_bool("SIMDIAG_RT_REPLAY", false)) return;

    const std::string out_dir = getenv_cstr("SIMDIAG_RT_REPLAY_DIR")
        ? std::string(getenv_cstr("SIMDIAG_RT_REPLAY_DIR"))
        : default_output_subdir("simdiag_rt_replay");
    std::filesystem::create_directories(out_dir);

    Eigen::VectorXd vmax_hw = Eigen::VectorXd::Constant(6, 0.5);
    if (cfg.qmax_hw.size() == 6 && cfg.qmin_hw.size() == 6) {
        // no-op; keep default plant speed if only workspace limits are known
    }

    if (cs.q_goal_hw.size() == 6 && cs.q_goal_hw.allFinite()) {
        (void)RunRtReplayCase(
            arm, cfg, "PTP",
            [&]() { return arm.Enqueue_Joint_PTP(cs.q_goal_hw); },
            cs.q_start_hw, vmax_hw, out_dir + "/rt_replay_ptp.csv");

        Eigen::MatrixXd seq(6, 2);
        seq.col(0) = 0.5 * (cs.q_start_hw + cs.q_goal_hw);
        seq.col(1) = cs.q_goal_hw;
        (void)RunRtReplayCase(
            arm, cfg, "MoveJSeq",
            [&]() { return arm.Enqueue_Joint_Sequence(seq); },
            cs.q_start_hw, vmax_hw, out_dir + "/rt_replay_movej.csv");
    }

    (void)RunRtReplayCase(
        arm, cfg, "MoveL",
        [&]() { return arm.Enqueue_Cartesian_Line(cs.tool_pose_target); },
        cs.q_start_hw, vmax_hw, out_dir + "/rt_replay_movel.csv");
}

static void PrintPlanSummary(const char* tag, const RobotArm::PlanReport& rep) {
    std::cout << "[SimDiag][" << tag << "] ok=" << (rep.ok ? 1 : 0)
              << " backend=" << rep.time_backend
              << " reason=" << rep.reason
              << " N=" << rep.N
              << " dt=" << std::fixed << std::setprecision(6) << rep.dt
              << " T_total=" << std::fixed << std::setprecision(6) << rep.T_total
              << " max_v_ratio=" << std::fixed << std::setprecision(6) << rep.max_v_ratio
              << " max_a_ratio=" << std::scientific << std::setprecision(6) << rep.max_a_ratio
              << " max_j_ratio=" << std::scientific << std::setprecision(6) << rep.max_j_ratio
              << " min_sigma="   << std::scientific << std::setprecision(6) << rep.min_sigma
              << " min_q_margin="<< std::fixed << std::setprecision(6) << rep.min_q_margin
              << " max_line_dev="<< std::fixed << std::setprecision(6) << rep.max_line_dev_m
              << " max_rot_err=" << std::fixed << std::setprecision(6) << rep.max_rot_err_rad
              << "\n" << std::flush;
}

static void PrintJointPathOscillationSummary(const char* tag, const Eigen::MatrixXd& q_knots) {
    if (q_knots.cols() < 2) {
        std::cout << "[SimDiag][" << tag << "][JointPath] insufficient_knots=" << q_knots.cols() << "\n";
        return;
    }

    Eigen::VectorXd total_variation = Eigen::VectorXd::Zero(q_knots.rows());
    Eigen::VectorXd net_motion = q_knots.col(q_knots.cols() - 1) - q_knots.col(0);
    Eigen::VectorXd max_step = Eigen::VectorXd::Zero(q_knots.rows());
    Eigen::VectorXi sign_flips = Eigen::VectorXi::Zero(q_knots.rows());
    Eigen::VectorXd prev_step = q_knots.col(1) - q_knots.col(0);

    for (int j = 0; j < q_knots.rows(); ++j) {
        total_variation[j] += std::abs(prev_step[j]);
        max_step[j] = std::abs(prev_step[j]);
    }

    for (int c = 2; c < q_knots.cols(); ++c) {
        const Eigen::VectorXd step = q_knots.col(c) - q_knots.col(c - 1);
        for (int j = 0; j < q_knots.rows(); ++j) {
            const double abs_step = std::abs(step[j]);
            total_variation[j] += abs_step;
            max_step[j] = std::max(max_step[j], abs_step);
            if (std::abs(prev_step[j]) > 1e-9 && abs_step > 1e-9 && prev_step[j] * step[j] < 0.0) {
                sign_flips[j] += 1;
            }
        }
        prev_step = step;
    }

    std::cout << "[SimDiag][" << tag << "][JointPath] knots=" << q_knots.cols()
              << " sign_flips=" << sign_flips.transpose()
              << " total_variation=" << total_variation.transpose()
              << " net_motion=" << net_motion.transpose()
              << " tv_over_net=";
    for (int j = 0; j < q_knots.rows(); ++j) {
        const double denom = std::max(1e-9, std::abs(net_motion[j]));
        std::cout << std::fixed << std::setprecision(3) << (total_variation[j] / denom);
        if (j + 1 < q_knots.rows()) std::cout << " ";
    }
    std::cout << " max_step=" << max_step.transpose() << "\n";
}

static bool ComputeSmoothnessMetrics(RobotArm& arm,
                                     const robot::TimeParameterizationResult& time_result,
                                     double sample_dt_s,
                                     SmoothnessMetrics* out,
                                     std::string* error = nullptr) {
    if (out == nullptr) {
        if (error) *error = "ComputeSmoothnessMetrics output pointer is null.";
        return false;
    }
    *out = SmoothnessMetrics();
    if (!time_result.ok) {
        return true;
    }

    std::vector<robot::TimedJointTrajectoryPoint> samples;
    std::string sample_error;
    if (!arm.SampleTrajectory(time_result.trajectory, sample_dt_s, &samples, &sample_error)) {
        if (error) *error = sample_error;
        return false;
    }
    if (samples.size() < 2) {
        return true;
    }

    double sum_sq_ddq = 0.0;
    double sum_sq_jerk = 0.0;
    int ddq_count = 0;
    int jerk_count = 0;
    int ddq_peak_count = 0;
    int jerk_sign_flips = 0;
    int critical_joint_reverse_count = 0;
    int internal_stop_count = 0;
    Eigen::VectorXd prev_jerk;
    std::vector<int> prev_joint_sign(static_cast<std::size_t>(samples.front().dq_model.size()), 0);
    Eigen::VectorXd net_joint_motion = samples.back().q_model.v - samples.front().q_model.v;
    std::vector<double> tcp_v_lin_mid_samples;

    for (std::size_t i = 0; i < samples.size(); ++i) {
        out->max_abs_dq = std::max(out->max_abs_dq, samples[i].dq_model.cwiseAbs().maxCoeff());
        out->max_abs_ddq = std::max(out->max_abs_ddq, samples[i].ddq_model.cwiseAbs().maxCoeff());
        sum_sq_ddq += samples[i].ddq_model.squaredNorm();
        ddq_count += samples[i].ddq_model.size();

        if (i == 0 || i + 1 >= samples.size()) {
            continue;
        }
        const Eigen::VectorXd prev = samples[i - 1].ddq_model;
        const Eigen::VectorXd curr = samples[i].ddq_model;
        const Eigen::VectorXd next = samples[i + 1].ddq_model;
        for (int j = 0; j < curr.size(); ++j) {
            const double abs_curr = std::abs(curr[j]);
            if (abs_curr > 1e-6 && abs_curr >= std::abs(prev[j]) && abs_curr >= std::abs(next[j])) {
                ddq_peak_count += 1;
            }
        }
    }

    for (std::size_t i = 1; i < samples.size(); ++i) {
        const double dt = std::max(1e-6, samples[i].time_from_start_s - samples[i - 1].time_from_start_s);
        const Eigen::VectorXd jerk = (samples[i].ddq_model - samples[i - 1].ddq_model) / dt;
        out->max_abs_jerk_proxy = std::max(out->max_abs_jerk_proxy, jerk.cwiseAbs().maxCoeff());
        sum_sq_jerk += jerk.squaredNorm();
        jerk_count += jerk.size();
        for (int j = 0; j < samples[i].dq_model.size(); ++j) {
            const int sign = (samples[i].dq_model[j] > 1e-6) ? 1 : ((samples[i].dq_model[j] < -1e-6) ? -1 : 0);
            if (j >= 3 && std::abs(net_joint_motion[j]) > 1e-4 &&
                sign != 0 && prev_joint_sign[static_cast<std::size_t>(j)] != 0 &&
                sign != prev_joint_sign[static_cast<std::size_t>(j)]) {
                critical_joint_reverse_count += 1;
            }
            if (sign != 0) {
                prev_joint_sign[static_cast<std::size_t>(j)] = sign;
            }
        }
        const pinocchio::SE3 tcp_prev = arm.fkTool(samples[i - 1].q_model.v);
        const pinocchio::SE3 tcp_curr = arm.fkTool(samples[i].q_model.v);
        const double alpha_mid =
            0.5 * (samples[i].time_from_start_s + samples[i - 1].time_from_start_s) /
            std::max(1e-9, time_result.trajectory.total_time_s);
        if (alpha_mid >= 0.10 && alpha_mid <= 0.90) {
            tcp_v_lin_mid_samples.push_back((tcp_curr.translation() - tcp_prev.translation()).norm() / dt);
        }
        if (i >= 2) {
            for (int j = 0; j < jerk.size(); ++j) {
                if (std::abs(prev_jerk[j]) > 1e-6 && std::abs(jerk[j]) > 1e-6 && prev_jerk[j] * jerk[j] < 0.0) {
                    jerk_sign_flips += 1;
                }
            }
        }
        prev_jerk = jerk;
    }

    if (ddq_count > 0) {
        out->rms_ddq = std::sqrt(sum_sq_ddq / static_cast<double>(ddq_count));
    }
    if (jerk_count > 0) {
        out->rms_jerk_proxy = std::sqrt(sum_sq_jerk / static_cast<double>(jerk_count));
    }
    const double total_time = std::max(1e-6, time_result.trajectory.total_time_s);
    out->ddq_peak_density = ddq_peak_count / total_time;
    out->jerk_sign_flip_density = jerk_sign_flips / total_time;
    out->critical_joint_reverse_density = critical_joint_reverse_count / total_time;
    if (time_result.debug_knot_q_model.size() >= 3 &&
        time_result.debug_knot_dq_model.size() == time_result.debug_knot_q_model.size() &&
        time_result.debug_segment_durations_s.size() + 1 == time_result.debug_knot_q_model.size()) {
        constexpr double kMotionThreshold = 1.2e-3;
        constexpr double kVelocityFloorRatio = 0.30;
        constexpr std::size_t kLookaheadSegments = 3;
        for (std::size_t i = 1; i + 1 < time_result.debug_knot_q_model.size(); ++i) {
            const double prev_T = std::max(1e-6, time_result.debug_segment_durations_s[i - 1]);
            const double next_T = std::max(1e-6, time_result.debug_segment_durations_s[i]);
            for (int j = 0; j < time_result.debug_knot_q_model[i].v.size(); ++j) {
                const double prev_delta =
                    time_result.debug_knot_q_model[i].v[j] - time_result.debug_knot_q_model[i - 1].v[j];
                const double next_delta =
                    time_result.debug_knot_q_model[i + 1].v[j] - time_result.debug_knot_q_model[i].v[j];
                if (std::abs(prev_delta) < kMotionThreshold || std::abs(next_delta) < kMotionThreshold) {
                    continue;
                }
                if (prev_delta * next_delta <= 0.0) {
                    continue;
                }
                const double expected_speed =
                    std::min(std::abs(prev_delta) / prev_T, std::abs(next_delta) / next_T);
                const double floor_speed = kVelocityFloorRatio * expected_speed;
                const double actual_speed = std::abs(time_result.debug_knot_dq_model[i][j]);
                if (actual_speed + 1e-9 < floor_speed) {
                    ++internal_stop_count;
                    continue;
                }

                if (actual_speed > 1e-6) {
                    continue;
                }

                int delayed_sign = 0;
                double delayed_total = 0.0;
                std::size_t future_hits = 0;
                for (std::size_t seg = i + 1;
                     seg < time_result.debug_knot_q_model.size() && future_hits < kLookaheadSegments;
                     ++seg) {
                    const double delta =
                        time_result.debug_knot_q_model[seg].v[j] - time_result.debug_knot_q_model[seg - 1].v[j];
                    if (std::abs(delta) <= kMotionThreshold) {
                        continue;
                    }
                    const int sign = (delta > 0.0) ? 1 : -1;
                    if (delayed_sign == 0) {
                        delayed_sign = sign;
                    } else if (delayed_sign != sign) {
                        delayed_total = 0.0;
                        break;
                    }
                    delayed_total += delta;
                    ++future_hits;
                }
                if (future_hits == 0 || std::abs(delayed_total) < kMotionThreshold) {
                    continue;
                }

                double recent_total = 0.0;
                std::size_t recent_hits = 0;
                const std::size_t recent_begin = (i > kLookaheadSegments) ? (i - kLookaheadSegments) : 1u;
                for (std::size_t seg = recent_begin; seg <= i; ++seg) {
                    const double delta =
                        time_result.debug_knot_q_model[seg].v[j] - time_result.debug_knot_q_model[seg - 1].v[j];
                    if (std::abs(delta) <= kMotionThreshold) {
                        continue;
                    }
                    recent_total += std::abs(delta);
                    ++recent_hits;
                }
                if (recent_hits == 0 || recent_total <= 1e-9) {
                    ++internal_stop_count;
                }
            }
        }
    }
    out->internal_stop_density = internal_stop_count / total_time;
    if (!tcp_v_lin_mid_samples.empty()) {
        const double mean =
            std::accumulate(tcp_v_lin_mid_samples.begin(), tcp_v_lin_mid_samples.end(), 0.0) /
            static_cast<double>(tcp_v_lin_mid_samples.size());
        double var = 0.0;
        int plateau_hits = 0;
        const double tol = std::max(0.005, 0.12 * mean);
        for (double v : tcp_v_lin_mid_samples) {
            const double dv = v - mean;
            var += dv * dv;
            if (std::abs(dv) <= tol) {
                ++plateau_hits;
            }
        }
        out->tcp_v_lin_cv_mid =
            (mean > 1e-9) ? (std::sqrt(var / static_cast<double>(tcp_v_lin_mid_samples.size())) / mean) : 0.0;
        out->tcp_v_lin_plateau_ratio_mid =
            static_cast<double>(plateau_hits) / static_cast<double>(tcp_v_lin_mid_samples.size());
    }
    return true;
}

static bool EvaluateMoveLMonotonicGate(RobotArm& arm,
                                       const robot::TimeParameterizationResult& time_result,
                                       const MoveLMonotonicGateConfig& cfg,
                                       MoveLMonotonicGateResult* out,
                                       std::string* error = nullptr) {
    if (out == nullptr) {
        if (error) *error = "EvaluateMoveLMonotonicGate output pointer is null.";
        return false;
    }
    *out = MoveLMonotonicGateResult();
    if (!time_result.ok || cfg.critical_joints.empty()) {
        return true;
    }

    std::vector<robot::TimedJointTrajectoryPoint> samples;
    std::string sample_error;
    if (!arm.SampleTrajectory(time_result.trajectory, cfg.sample_dt_s, &samples, &sample_error)) {
        if (error) *error = sample_error;
        return false;
    }
    if (samples.size() < 2) {
        return true;
    }

    const int dof = samples.front().q_model.v.size();
    for (int joint_idx : cfg.critical_joints) {
        if (joint_idx < 0 || joint_idx >= dof) {
            continue;
        }

        const double net_motion =
            samples.back().q_model.v[joint_idx] - samples.front().q_model.v[joint_idx];
        if (std::abs(net_motion) < cfg.min_net_motion_rad) {
            continue;
        }
        const int expected_sign = (net_motion > 0.0) ? 1 : -1;

        MoveLMonotonicJointStat js;
        js.joint_index_1based = joint_idx + 1;
        js.net_motion_rad = net_motion;

        int prev_sign = 0;
        for (std::size_t i = 1; i < samples.size(); ++i) {
            const double dq = samples[i].q_model.v[joint_idx] - samples[i - 1].q_model.v[joint_idx];
            const int sign = (dq > cfg.sign_eps_rad) ? 1 : ((dq < -cfg.sign_eps_rad) ? -1 : 0);
            if (sign == 0) {
                continue;
            }
            js.active_steps++;
            if (sign != expected_sign) {
                js.opposite_sign_steps++;
            }
            if (prev_sign != 0 && sign != prev_sign) {
                js.sign_reversals++;
            }
            prev_sign = sign;
        }

        if (js.active_steps == 0) {
            continue;
        }
        if (js.active_steps < cfg.min_active_steps) {
            continue;
        }
        js.allowed_opposite_steps = std::max(
            cfg.max_opposite_sign_steps,
            static_cast<int>(std::ceil(cfg.max_opposite_ratio * static_cast<double>(js.active_steps))));
        js.opposite_ratio =
            static_cast<double>(js.opposite_sign_steps) /
            static_cast<double>(std::max(1, js.active_steps));
        if (js.sign_reversals > cfg.max_sign_reversals ||
            js.opposite_sign_steps > js.allowed_opposite_steps) {
            out->pass = false;
            out->joint_stats.push_back(js);
        }
    }

    if (!out->pass) {
        out->reason = FormatMonotonicGateFailureReason(*out);
    }
    return true;
}

static void ApplyIKParamsFromEnvOrCfg(RobotArm& arm, const Config& cfg) {
    const int max_it = getenv_int("SIMDIAG_IK_MAX_ITERS", 1200);
    const double eps_pos = getenv_double("SIMDIAG_IK_EPS_POS", cfg.ik_ws_tol_pos_m);
    const double eps_rot = getenv_double("SIMDIAG_IK_EPS_ROT", cfg.ik_ws_tol_rot_rad);
    const double lam_min = getenv_double("SIMDIAG_IK_LAMBDA_MIN", 1e-6);
    const double lam_max = getenv_double("SIMDIAG_IK_LAMBDA_MAX", 2.0);
    const double lam_cap = getenv_double("SIMDIAG_IK_LAMBDA_CAP", lam_max);
    const double gain    = getenv_double("SIMDIAG_IK_GAIN", 0.6);

    arm.Set_Cartesian_IK_Solver_Params(max_it, eps_pos, eps_rot);
    arm.Set_DLS_Lambda_Range(lam_min, lam_max);
    arm.Set_DLS_Lambda_Cap(lam_cap);
    arm.Set_Cartesian_IK_Gain(gain);

    std::cout << "[SimDiag][IKCFG] max_it=" << max_it
              << " eps_pos=" << eps_pos
              << " eps_rot=" << eps_rot
              << " lambda=[" << lam_min << "," << lam_max << "]"
              << " cap=" << lam_cap
              << " gain=" << gain << "\n";
}


// --- IKConsistency (FK -> IK -> FK) ---
static bool RunIKConsistencyCheck(RobotArm& arm, const Config& cfg)
{
    if (!getenv_bool("SIMDIAG_IK_CONSISTENCY", false)) return true;

    const int samples = std::max(1, getenv_int("SIMDIAG_IK_CONSISTENCY_SAMPLES", 200));
    const int print_fails = std::max(0, getenv_int("SIMDIAG_IK_CONSISTENCY_PRINT_FAILS", 12));
    const double tol_pos = getenv_double("SIMDIAG_IK_CONSISTENCY_TOL_POS", cfg.ik_ws_tol_pos_m);
    const double tol_rot = getenv_double("SIMDIAG_IK_CONSISTENCY_TOL_ROT", cfg.ik_ws_tol_rot_rad);
    const double seed_sigma = getenv_double("SIMDIAG_IK_SEED_SIGMA", 0.08);
    const double seed_clip  = getenv_double("SIMDIAG_IK_SEED_CLIP", 0.12);

    Eigen::VectorXd qmin = cfg.qmin_hw;
    Eigen::VectorXd qmax = cfg.qmax_hw;
    if (qmin.size() != 6 || qmax.size() != 6)
    {
        qmin = Eigen::VectorXd::Constant(6, -M_PI);
        qmax = Eigen::VectorXd::Constant(6,  M_PI);
    }

    std::mt19937 rng(0xC0FFEEu);
    std::uniform_real_distribution<double> uni01(0.0, 1.0);
    std::normal_distribution<double> normal01(0.0, 1.0);

    int pass = 0, fail = 0, printed = 0;

    std::cout << "[SimDiag][IKConsistency] samples=" << samples
              << " tol_pos=" << std::fixed << std::setprecision(6) << tol_pos
              << " tol_rot=" << std::fixed << std::setprecision(6) << tol_rot
              << " seed_sigma=" << std::fixed << std::setprecision(6) << seed_sigma
              << " seed_clip=" << std::fixed << std::setprecision(6) << seed_clip
              << "\n";

    for (int k = 0; k < samples; ++k)
    {
        Eigen::VectorXd q_true_hw(6);
        for (int i = 0; i < 6; ++i)
        {
            const double r = uni01(rng);
            q_true_hw[i] = qmin[i] + r * (qmax[i] - qmin[i]);
        }

        Eigen::VectorXd q_seed_hw = q_true_hw;
        for (int i = 0; i < 6; ++i)
        {
            double dn = normal01(rng) * seed_sigma;
            if (dn >  seed_clip) dn =  seed_clip;
            if (dn < -seed_clip) dn = -seed_clip;
            q_seed_hw[i] += dn;
            if (q_seed_hw[i] < qmin[i]) q_seed_hw[i] = qmin[i];
            if (q_seed_hw[i] > qmax[i]) q_seed_hw[i] = qmax[i];
        }

        const Eigen::VectorXd q_true_model = arm.HwToModel(q_true_hw);
        const Eigen::VectorXd q_seed_model = arm.HwToModel(q_seed_hw);

        const pinocchio::SE3 T_target = arm.fkTool(q_true_model);

        Eigen::VectorXd q_sol_model = q_seed_model;
        double best_pos = 0.0, best_rot = 0.0;
        const bool ok = arm.ikDLS(T_target, q_sol_model, q_true_model, &best_pos, &best_rot);

        const pinocchio::SE3 T_sol = arm.fkTool(q_sol_model);
        const double pos_err = (T_sol.translation() - T_target.translation()).norm();
        const double rot_err = pinocchio::log3(T_sol.rotation().transpose() * T_target.rotation()).norm();

        const bool pass_one = ok && (pos_err <= tol_pos) && (rot_err <= tol_rot);
        if (pass_one) { ++pass; continue; }

        ++fail;
        if (printed < print_fails)
        {
            ++printed;
            std::cout << "[SimDiag][IKConsistency][FAIL] k=" << k
                      << " reason=" << (ok ? "not_converged" : "ik_failed")
                      << " pos_err=" << std::fixed << std::setprecision(6) << pos_err
                      << " rot_err=" << std::fixed << std::setprecision(6) << rot_err
                      << "\n";
            PrintVecLine("  q_seed_hw", q_seed_hw);
            PrintVecLine("  q_true_hw", q_true_hw);
            const Eigen::VectorXd q_sol_hw = arm.ModelToHw(q_sol_model);
            PrintVecLine("  q_sol_hw", q_sol_hw);
        }
    }

    std::cout << "[SimDiag][IKConsistency] pass=" << pass << " fail=" << fail << "\n";
    return (fail == 0);
}

// --- Jacobian TCP consistency (analytic vs finite diff) ---
static bool RunJacobianTcpCheck(RobotArm& arm, const Config& cfg, const Case& cs)
{
    (void)cfg;
    if (!getenv_bool("SIMDIAG_JACOBIAN_TCP", false)) return true;

    const int samples = std::max(1, getenv_int("SIMDIAG_JACOBIAN_TCP_SAMPLES", 40));
    const double dq_eps = getenv_double("SIMDIAG_JACOBIAN_TCP_DQ_EPS", 1e-6);

    double max_err = 0.0;
    RobotArm::PlanReport rep;
    const bool ok = arm.SelfTest_JacobianTcpConsistency(cs.q_start_hw, samples, dq_eps, &max_err, &rep);

    std::cout << "[SimDiag][JacobianTcp] ok=" << (ok ? 1 : 0)
              << " samples=" << samples
              << " dq_eps=" << std::scientific << std::setprecision(6) << dq_eps
              << " max_err=" << std::scientific << std::setprecision(6) << max_err
              << " reason=" << (rep.reason.empty() ? std::string("ok") : rep.reason)
              << "\n";
    return ok;
}


static bool RunOneMoveL(RobotArm& arm,
                        const Eigen::VectorXd& q_start_hw,
                        const Eigen::VectorXd& pose_target,
                        const char* tag,
                        RobotArm::PlanReport* rep_out = nullptr,
                        robot::TimeParameterizationResult* time_result_out = nullptr)
{
    Eigen::MatrixXd q_traj;
    RobotArm::PlanReport rep;
    const bool ok = arm.SelfTest_MoveL(q_start_hw, pose_target, &q_traj, &rep, time_result_out);
    PrintPlanSummary(tag, rep);
    if (q_traj.cols() > 0) {
        PrintJointPathOscillationSummary(tag, q_traj);
    }
    if (rep_out) *rep_out = rep;
    return ok;
}

static bool RunCase102Replay(RobotArm& arm,
                             const Eigen::VectorXd& q_start_hw,
                             const Eigen::VectorXd& pose_target_requested,
                             const std::string& trace_dir,
                             double trace_dt_s) {
    const std::array<double, 11> try_scales{{1.0, 0.85, 0.7, 0.6, 0.5, 0.4, 0.35, 0.25, 0.15, 0.10, 0.05}};
    const bool accum_enable = getenv_bool("CASE102_ACCUM_ENABLE", true);
    const int accum_max_segments = std::max(1, getenv_int("CASE102_ACCUM_MAX_SEGMENTS", 12));
    double accum_done_tol_m =
        std::max(5e-5, getenv_double("CASE102_ACCUM_DONE_TOL_M", 0.003));
    const bool accum_translation_only = getenv_bool("CASE102_ACCUM_TRANSLATION_ONLY", true);
    const bool translation_prefer_regular = getenv_bool("CASE102_TRANSLATION_PREFER_REGULAR", true);
    const double rot_req_eps_rad =
        std::max(1e-4, getenv_double("CASE102_TRANSLATION_ONLY_ROT_REQ_EPS_RAD", 0.02));
    const double seg_min_progress_ratio =
        std::clamp(getenv_double("CASE102_SEG_MIN_PROGRESS_RATIO", 0.18), 0.0, 1.0);
    const double seg_min_progress_m = std::max(2e-4, getenv_double("CASE102_SEG_MIN_PROGRESS_M", 0.001));
    const bool strict_line_only =
        getenv_bool("CASE102_REPLAY_STRICT_LINE_ONLY", true);
    const bool disallow_approach_fallback_non_singular =
        getenv_bool("CASE102_REPLAY_DISALLOW_APPROACH_FALLBACK", true);
    const bool allow_movej_fallback =
        getenv_bool("CASE102_REPLAY_ALLOW_MOVEJ_FALLBACK", false);
    const double singular_q5_abs_rad =
        std::clamp(getenv_double("CASE102_REPLAY_SINGULAR_Q5_ABS_RAD", 0.10), 0.01, 0.80);
    const double cart_line_dev_limit_m =
        std::clamp(getenv_double("CASE102_REPLAY_CART_LINE_DEV_LIMIT_M", 1e-3), 1e-5, 5e-3);
    const double cart_end_offaxis_limit_m =
        std::clamp(getenv_double("CASE102_REPLAY_CART_END_OFFAXIS_LIMIT_M", 1e-3), 1e-5, 5e-3);
    const double cart_end_err_limit_m =
        std::clamp(getenv_double("CASE102_REPLAY_CART_END_ERR_LIMIT_M", 2e-4), 1e-5, 5e-3);
    const double cart_path_ratio_max =
        std::clamp(getenv_double("CASE102_REPLAY_CART_PATH_RATIO_MAX", 1.06), 1.0, 4.0);
    const double cart_backtrack_limit_m =
        std::clamp(getenv_double("CASE102_REPLAY_CART_BACKTRACK_LIMIT_M", 4e-4), 1e-6, 5e-2);
    const int cart_sign_flips_max =
        std::clamp(getenv_int("CASE102_REPLAY_CART_SIGN_FLIPS_MAX", 1), 0, 50);
    const double cart_speed_cv_mid_max =
        std::clamp(getenv_double("CASE102_REPLAY_CART_SPEED_CV_MID_MAX", 0.40), 0.01, 5.0);
    const double cart_speed_ripple_mid_max =
        std::clamp(getenv_double("CASE102_REPLAY_CART_SPEED_RIPPLE_MID_MAX", 0.005), 1e-4, 1.0);
    const double cart_speed_trough_density_mid_max =
        std::clamp(getenv_double("CASE102_REPLAY_CART_SPEED_TROUGH_DENSITY_MID_MAX", 0.06), 0.0, 1.0);
    if (strict_line_only) {
        // Strict replay should not stop early by millimeters when endpoint tolerance is
        // sub-millimeter. Bind accumulation completion tolerance to endpoint gate.
        accum_done_tol_m = std::min(accum_done_tol_m, cart_end_err_limit_m);
    }

    const Eigen::VectorXd pose_start = arm.Where_Is_Tool(q_start_hw);
    if (pose_start.size() != 6 || !pose_start.allFinite()) {
        std::cout << "[SimDiag][case102_replay] ok=0 reason=invalid_pose_start\n";
        return false;
    }
    Eigen::VectorXd delta_requested = pose_target_requested - pose_start;

    PrintVecLine("case102_q_start_hw", q_start_hw);
    PrintVecLine("case102_pose_start", pose_start);
    PrintVecLine("case102_pose_target_req", pose_target_requested);
    PrintVecLine("case102_delta_req", delta_requested);

    const bool translation_only_request =
        delta_requested.tail<3>().norm() <= rot_req_eps_rad;
    std::cout << "[SimDiag][case102_replay] mode"
              << " translation_only_req=" << (translation_only_request ? 1 : 0)
              << " rot_req_norm=" << delta_requested.tail<3>().norm()
              << " rot_req_eps=" << rot_req_eps_rad
              << "\n";
    if (translation_only_request) {
        // Keep replay behavior aligned with runtime case102 translation mode:
        // do not accumulate artificial orientation deltas caused by +/-pi wrapping.
        delta_requested.tail<3>().setZero();
    }
    const int max_segments =
        (accum_enable && (!accum_translation_only || translation_only_request)) ? accum_max_segments : 1;

    auto extract_q_end_hw = [&](const robot::TimeParameterizationResult& time_result,
                                const Eigen::VectorXd& q_default_hw) {
        if (!time_result.trajectory.points.empty()) {
            const Eigen::VectorXd q_end_hw = arm.ModelToHw(time_result.trajectory.points.back().q_model.v);
            if (q_end_hw.size() == 6 && q_end_hw.allFinite()) {
                return q_end_hw;
            }
        }
        return q_default_hw;
    };
    auto extract_pose_end_hw = [&](const Eigen::VectorXd& q_end_hw,
                                   const Eigen::VectorXd& pose_fallback) {
        if (q_end_hw.size() == 6 && q_end_hw.allFinite()) {
            const Eigen::VectorXd pose_end = arm.Where_Is_Tool(q_end_hw);
            if (pose_end.size() == 6 && pose_end.allFinite()) {
                return pose_end;
            }
        }
        return pose_fallback;
    };

    bool ok = false;
    std::string selected_path = "none";
    double selected_scale = 0.0;
    int planned_segments = 0;
    Eigen::VectorXd pose_target_executed = pose_start;
    Eigen::VectorXd q_goal_hw = q_start_hw;
    Eigen::VectorXd q_plan_start = q_start_hw;
    Eigen::VectorXd pose_plan_start = pose_start;
    double scale_hint = 1.0;
    robot::TimeParameterizationResult selected_time_result;
    bool selected_time_result_valid = false;
    const bool use_main_planner =
        getenv_bool("CASE102_REPLAY_USE_MAIN_PLANNER", true);

    auto segment_progress_ok = [&](const Eigen::VectorXd& q_start_ref,
                                   const Eigen::VectorXd& pose_start_ref,
                                   const Eigen::VectorXd& pose_try,
                                   const Eigen::VectorXd& q_end_hw,
                                   const Eigen::VectorXd& pose_end_hw) -> bool {
        if (!translation_only_request) return true;
        if (!(q_end_hw.size() == 6 && q_end_hw.allFinite() &&
              pose_end_hw.size() == 6 && pose_end_hw.allFinite())) {
            return false;
        }
        const Eigen::Vector3d req_vec = pose_try.head<3>() - pose_start_ref.head<3>();
        const double req_step_m = req_vec.norm();
        if (req_step_m < 1e-6) return true;
        const Eigen::Vector3d exec_vec = pose_end_hw.head<3>() - pose_start_ref.head<3>();
        const double exec_step_m = exec_vec.norm();
        const double min_step_m = std::min(
            req_step_m, std::max(seg_min_progress_m, req_step_m * seg_min_progress_ratio));
        const Eigen::Vector3d req_dir = req_vec / req_step_m;
        const double exec_proj_m = exec_vec.dot(req_dir);
        const double q_delta_inf = (q_end_hw - q_start_ref).cwiseAbs().maxCoeff();
        if (exec_step_m + 1e-9 < min_step_m ||
            exec_proj_m + 1e-9 < 0.8 * min_step_m ||
            q_delta_inf < 1e-5) {
            std::cout << "[SimDiag][case102_replay] reject_progress req_step_m=" << req_step_m
                      << " min_step_m=" << min_step_m
                      << " exec_step_m=" << exec_step_m
                      << " exec_proj_m=" << exec_proj_m
                      << " q_delta_inf=" << q_delta_inf
                      << "\n";
            return false;
        }
        return true;
    };

    auto count_sign_flips = [&](const std::vector<double>& x, double eps) {
        int prev = 0;
        int flips = 0;
        for (double v : x) {
            int s = 0;
            if (v > eps) {
                s = 1;
            } else if (v < -eps) {
                s = -1;
            }
            if (s == 0) {
                continue;
            }
            if (prev != 0 && s != prev) {
                ++flips;
            }
            prev = s;
        }
        return flips;
    };

    auto speed_stopgo = [&](const std::vector<double>& speed,
                            double* cv_mid_out,
                            double* ripple_mid_out,
                            double* steady_ratio_mid_out,
                            double* trough_density_mid_out) {
        if (!cv_mid_out || !ripple_mid_out || !steady_ratio_mid_out ||
            !trough_density_mid_out) {
            return;
        }
        *cv_mid_out = 0.0;
        *ripple_mid_out = 0.0;
        *steady_ratio_mid_out = 0.0;
        *trough_density_mid_out = 0.0;
        if (speed.size() < 8) {
            return;
        }
        const std::size_t n = speed.size();
        std::size_t lo = static_cast<std::size_t>(0.1 * static_cast<double>(n));
        std::size_t hi = static_cast<std::size_t>(0.9 * static_cast<double>(n));
        if (hi <= lo + 5) {
            lo = 1;
            hi = n - 1;
        }
        if (hi <= lo + 5 || hi > n) {
            return;
        }
        std::vector<double> mid(speed.begin() + static_cast<std::ptrdiff_t>(lo),
                                speed.begin() + static_cast<std::ptrdiff_t>(hi));
        if (mid.empty()) {
            return;
        }
        const double mean_mid =
            std::accumulate(mid.begin(), mid.end(), 0.0) / static_cast<double>(mid.size());
        if (mean_mid <= 1e-9) {
            return;
        }
        const auto quantile = [](std::vector<double> values, double q) {
            if (values.empty()) {
                return 0.0;
            }
            q = std::clamp(q, 0.0, 1.0);
            std::sort(values.begin(), values.end());
            const double idx = q * static_cast<double>(values.size() - 1);
            const std::size_t i0 = static_cast<std::size_t>(std::floor(idx));
            const std::size_t i1 = std::min(values.size() - 1, i0 + 1);
            const double w = idx - static_cast<double>(i0);
            return (1.0 - w) * values[i0] + w * values[i1];
        };
        const double q50 = quantile(mid, 0.50);
        const double q80 = quantile(mid, 0.80);
        const double cruise_ref = std::max(1e-9, std::max(q50, q80));
        const double cruise_band = std::max(1e-9, 0.06 * cruise_ref);
        const double cruise_lo = cruise_ref - cruise_band;
        const double cruise_hi = cruise_ref + cruise_band;
        std::size_t run_lo = 0;
        std::size_t run_len = 0;
        std::size_t best_lo = 0;
        std::size_t best_len = 0;
        for (std::size_t i = 0; i < mid.size(); ++i) {
            const bool in_cruise = (mid[i] >= cruise_lo) && (mid[i] <= cruise_hi);
            if (in_cruise) {
                if (run_len == 0) {
                    run_lo = i;
                }
                ++run_len;
            } else if (run_len > 0) {
                if (run_len > best_len) {
                    best_len = run_len;
                    best_lo = run_lo;
                }
                run_len = 0;
            }
        }
        if (run_len > best_len) {
            best_len = run_len;
            best_lo = run_lo;
        }
        *steady_ratio_mid_out =
            static_cast<double>(best_len) /
            std::max(1.0, static_cast<double>(mid.size()));
        const std::size_t min_steady_len =
            std::max<std::size_t>(12, static_cast<std::size_t>(0.20 * mid.size()));
        if (best_len >= min_steady_len && best_lo + best_len <= mid.size()) {
            std::vector<double> steady(mid.begin() + static_cast<std::ptrdiff_t>(best_lo),
                                       mid.begin() + static_cast<std::ptrdiff_t>(best_lo + best_len));
            const double steady_mean =
                std::accumulate(steady.begin(), steady.end(), 0.0) /
                static_cast<double>(steady.size());
            double steady_var = 0.0;
            for (double v : steady) {
                const double dv = v - steady_mean;
                steady_var += dv * dv;
            }
            steady_var /= static_cast<double>(steady.size());
            *cv_mid_out = std::sqrt(std::max(0.0, steady_var)) /
                          std::max(1e-9, steady_mean);
            std::vector<double> abs_dev;
            abs_dev.reserve(steady.size());
            for (double v : steady) {
                abs_dev.push_back(std::abs(v - cruise_ref));
            }
            *ripple_mid_out = quantile(abs_dev, 0.95) / cruise_ref;
        } else {
            double var_mid = 0.0;
            for (double v : mid) {
                const double dv = v - mean_mid;
                var_mid += dv * dv;
            }
            var_mid /= static_cast<double>(mid.size());
            *cv_mid_out = std::sqrt(std::max(0.0, var_mid)) / std::max(1e-9, mean_mid);
            const double p05 = quantile(mid, 0.05);
            const double p95 = quantile(mid, 0.95);
            *ripple_mid_out = std::max(0.0, 0.5 * (p95 - p05) / std::max(1e-9, q50));
        }
        const double trough_thr = 0.90 * cruise_ref;
        const double neigh_thr = 1.02 * cruise_ref;
        int trough_count = 0;
        for (std::size_t i = 1; i + 1 < mid.size(); ++i) {
            if (mid[i] < trough_thr && mid[i - 1] > neigh_thr &&
                mid[i + 1] > neigh_thr) {
                ++trough_count;
            }
        }
        *trough_density_mid_out =
            static_cast<double>(trough_count) / std::max(1.0, static_cast<double>(mid.size()));
    };

    auto translation_cartesian_audit_ok = [&](const robot::TimeParameterizationResult& tr,
                                               const Eigen::VectorXd& pose_start_ref,
                                               const Eigen::VectorXd& pose_try,
                                               const std::string& tag,
                                               bool geometry_only) -> bool {
        if (!translation_only_request || !strict_line_only) {
            return true;
        }
        if (!tr.ok || tr.trajectory.points.empty()) {
            return false;
        }
        const Eigen::Vector3d p0 = pose_start_ref.head<3>();
        const Eigen::Vector3d p1 = pose_try.head<3>();
        const Eigen::Vector3d req_delta = p1 - p0;
        const double req_dist = req_delta.norm();
        if (!(req_dist > 1e-9) || !std::isfinite(req_dist)) {
            return false;
        }
        const Eigen::Vector3d dir = req_delta / req_dist;

        std::vector<robot::TimedJointTrajectoryPoint> sampled_points;
        const std::vector<robot::TimedJointTrajectoryPoint>* points = &tr.trajectory.points;
        std::string sample_error;
        const double sample_dt = std::max(0.002, trace_dt_s * 0.5);
        if (arm.SampleTrajectory(tr.trajectory, sample_dt, &sampled_points, &sample_error) &&
            !sampled_points.empty()) {
            points = &sampled_points;
        }

        std::vector<Eigen::Vector3d> p_hist;
        std::vector<double> t_hist;
        p_hist.reserve(points->size() + 1);
        t_hist.reserve(points->size() + 1);
        p_hist.push_back(p0);
        t_hist.push_back(0.0);

        double max_line_dev = 0.0;
        for (const auto& pt : *points) {
            if (pt.q_model.v.size() != 6 || !pt.q_model.v.allFinite()) {
                return false;
            }
            Eigen::VectorXd q_hw;
            try {
                q_hw = arm.ModelToHw(pt.q_model.v);
            } catch (...) {
                return false;
            }
            if (q_hw.size() != 6 || !q_hw.allFinite()) {
                return false;
            }
            Eigen::VectorXd pose_hw;
            try {
                pose_hw = arm.Where_Is_Tool(q_hw);
            } catch (...) {
                return false;
            }
            if (pose_hw.size() != 6 || !pose_hw.allFinite()) {
                return false;
            }
            const Eigen::Vector3d p = pose_hw.head<3>();
            const Eigen::Vector3d rel = p - p0;
            const double s = rel.dot(dir);
            const Eigen::Vector3d p_line = p0 + s * dir;
            max_line_dev = std::max(max_line_dev, (p - p_line).norm());

            double t_sample = std::isfinite(pt.time_from_start_s) ? pt.time_from_start_s
                                                                  : (t_hist.back() + sample_dt);
            if (t_sample <= t_hist.back()) {
                t_sample = t_hist.back() + 1e-4;
            }
            p_hist.push_back(p);
            t_hist.push_back(t_sample);
        }

        if (p_hist.size() < 2) {
            return false;
        }
        const Eigen::Vector3d p_last = p_hist.back();
        const Eigen::Vector3d end_delta = p_last - p0;
        const double end_progress = end_delta.dot(dir);
        const Eigen::Vector3d end_offaxis_vec = end_delta - end_progress * dir;
        const double end_err = (end_delta - req_delta).norm();
        const double step_noise_m = std::max(1e-6, req_dist * 1e-4);
        const double progress_noise_m = std::max(5e-7, req_dist * 5e-5);

        double path_len_m = 0.0;
        double progress_backtrack_m = 0.0;
        std::vector<double> progress_vel;
        std::vector<double> speed_hist;
        progress_vel.reserve(p_hist.size());
        speed_hist.reserve(p_hist.size());
        for (std::size_t i = 1; i < p_hist.size(); ++i) {
            const double dt = std::max(1e-4, t_hist[i] - t_hist[i - 1]);
            const Eigen::Vector3d dp = p_hist[i] - p_hist[i - 1];
            const double dp_norm = dp.norm();
            if (dp_norm < step_noise_m) {
                continue;
            }
            path_len_m += dp_norm;
            speed_hist.push_back(dp_norm / dt);
            const double prev_s = (p_hist[i - 1] - p0).dot(dir);
            const double curr_s = (p_hist[i] - p0).dot(dir);
            const double ds = curr_s - prev_s;
            const double ds_use = (std::abs(ds) >= progress_noise_m) ? ds : 0.0;
            progress_vel.push_back(ds_use / dt);
            if (ds_use < 0.0) {
                progress_backtrack_m += -ds_use;
            }
        }
        const double path_ratio = path_len_m / req_dist;
        const int progress_sign_flips = count_sign_flips(progress_vel, 1e-4);
        double speed_cv_mid = 0.0;
        double speed_ripple_mid = 0.0;
        double speed_steady_ratio_mid = 0.0;
        double speed_trough_density_mid = 0.0;
        speed_stopgo(speed_hist,
                     &speed_cv_mid,
                     &speed_ripple_mid,
                     &speed_steady_ratio_mid,
                     &speed_trough_density_mid);

        auto required_steady_ratio_mid = [&](double req_dist_m) {
            if (!std::isfinite(req_dist_m) || req_dist_m < 0.06) {
                return 0.18;
            }
            if (req_dist_m >= 0.10) {
                return 0.38;
            }
            return 0.30;
        };
        const double geom_slack_m = 2.0e-5;
        const bool bad_line =
            max_line_dev > (cart_line_dev_limit_m + 0.25 * geom_slack_m);
        const bool bad_offaxis =
            end_offaxis_vec.norm() > (cart_end_offaxis_limit_m + 0.25 * geom_slack_m);
        const bool bad_end =
            end_err > (cart_end_err_limit_m + geom_slack_m);
        const bool short_segment_relax = (req_dist < 0.03);
        const double path_ratio_limit =
            short_segment_relax ? std::max(cart_path_ratio_max, 1.20)
                                : cart_path_ratio_max;
        const bool bad_ratio = !geometry_only && (path_ratio > path_ratio_limit);
        const bool bad_backtrack = !geometry_only && !short_segment_relax &&
                                   (progress_backtrack_m > cart_backtrack_limit_m);
        const bool bad_flips = !geometry_only && !short_segment_relax &&
                               (progress_sign_flips > cart_sign_flips_max);
        const double steady_ratio_req = required_steady_ratio_mid(req_dist);
        const bool bad_steady_ratio =
            !geometry_only && !short_segment_relax && (req_dist >= 0.06) &&
            (!std::isfinite(speed_steady_ratio_mid) ||
             speed_steady_ratio_mid < steady_ratio_req);
        const bool ripple_gate_active =
            std::isfinite(speed_steady_ratio_mid) &&
            (speed_steady_ratio_mid >= steady_ratio_req);
        const bool bad_cv = !geometry_only && !short_segment_relax &&
                            std::isfinite(speed_cv_mid) &&
                            speed_cv_mid > cart_speed_cv_mid_max;
        const bool bad_ripple = !geometry_only && !short_segment_relax &&
                                ripple_gate_active &&
                                std::isfinite(speed_ripple_mid) &&
                                speed_ripple_mid > cart_speed_ripple_mid_max;
        const bool bad_trough = !geometry_only && !short_segment_relax &&
                                std::isfinite(speed_trough_density_mid) &&
                                speed_trough_density_mid > cart_speed_trough_density_mid_max;

        // Keep geometric constraints as hard gates, but use wider hard envelopes
        // for shape metrics to avoid false "no-motion" rejects in strict replay.
        const double path_ratio_hard_limit =
            short_segment_relax ? std::max(path_ratio_limit, 1.35)
                                : std::max(path_ratio_limit + 0.06, path_ratio_limit * 1.12);
        const double backtrack_hard_limit =
            std::max(cart_backtrack_limit_m * 3.0, cart_backtrack_limit_m + 1.2e-3);
        const int sign_flips_hard_limit = std::max(cart_sign_flips_max + 2, 3);
        const double speed_cv_hard_limit =
            std::max(cart_speed_cv_mid_max * 2.6, cart_speed_cv_mid_max + 0.45);
        const double speed_ripple_hard_limit =
            std::max(cart_speed_ripple_mid_max * 3.0,
                     cart_speed_ripple_mid_max + 0.010);
        const double speed_trough_hard_limit =
            std::max(cart_speed_trough_density_mid_max * 2.5,
                     cart_speed_trough_density_mid_max + 0.08);
        const double steady_ratio_hard_min =
            std::max(0.05, steady_ratio_req - 0.08);
        const bool hard_ratio = !geometry_only && std::isfinite(path_ratio) &&
                                path_ratio > path_ratio_hard_limit;
        const bool hard_backtrack = !geometry_only && !short_segment_relax &&
                                    std::isfinite(progress_backtrack_m) &&
                                    progress_backtrack_m > backtrack_hard_limit;
        const bool hard_flips = !geometry_only && !short_segment_relax &&
                                progress_sign_flips > sign_flips_hard_limit;
        const bool hard_cv = !geometry_only && !short_segment_relax &&
                             std::isfinite(speed_cv_mid) &&
                             speed_cv_mid > speed_cv_hard_limit;
        const bool hard_ripple = !geometry_only && !short_segment_relax &&
                                 ripple_gate_active &&
                                 std::isfinite(speed_ripple_mid) &&
                                 speed_ripple_mid > speed_ripple_hard_limit;
        const bool hard_trough = !geometry_only && !short_segment_relax &&
                                 std::isfinite(speed_trough_density_mid) &&
                                 speed_trough_density_mid > speed_trough_hard_limit;
        const bool hard_fail = bad_line || bad_offaxis || bad_end || hard_ratio ||
                               hard_backtrack || hard_flips ||
                               hard_cv ||
                               hard_ripple || hard_trough;
        const bool soft_fail =
            bad_ratio || bad_backtrack || bad_flips || bad_steady_ratio ||
            bad_cv || bad_ripple || bad_trough;

        if (hard_fail) {
            std::cout << "[SimDiag][case102_replay] reject_cart_audit"
                      << " tag=" << tag
                      << " req_dist_m=" << req_dist
                      << " max_line_dev_m=" << max_line_dev
                      << " path_ratio=" << path_ratio
                      << " end_offaxis_m=" << end_offaxis_vec.norm()
                      << " end_err_m=" << end_err
                      << " backtrack_m=" << progress_backtrack_m
                      << " sign_flips=" << progress_sign_flips
                      << " speed_cv_mid=" << speed_cv_mid
                      << " speed_ripple_mid=" << speed_ripple_mid
                      << " speed_steady_ratio_mid=" << speed_steady_ratio_mid
                      << " speed_steady_ratio_req=" << steady_ratio_req
                      << " speed_trough_density_mid=" << speed_trough_density_mid
                      << " geometry_only=" << (geometry_only ? 1 : 0)
                      << " limits=(" << cart_line_dev_limit_m
                      << "," << cart_end_offaxis_limit_m
                      << "," << cart_end_err_limit_m
                      << "," << path_ratio_limit
                      << "," << cart_backtrack_limit_m
                      << "," << cart_sign_flips_max
                      << "," << cart_speed_cv_mid_max
                      << "," << steady_ratio_req
                      << "," << cart_speed_ripple_mid_max
                      << "," << cart_speed_trough_density_mid_max
                      << ") hard_shape_limits=("
                      << path_ratio_hard_limit << ","
                      << backtrack_hard_limit << ","
                      << sign_flips_hard_limit << ","
                      << speed_cv_hard_limit << ","
                      << steady_ratio_hard_min << ","
                      << speed_ripple_hard_limit << ","
                      << speed_trough_hard_limit
                      << ") short_segment_relax=" << (short_segment_relax ? 1 : 0)
                      << "\n";
            return false;
        }
        if (soft_fail) {
            std::cout << "[SimDiag][case102_replay] warn_cart_audit_soft"
                      << " tag=" << tag
                      << " req_dist_m=" << req_dist
                      << " path_ratio=" << path_ratio
                      << " backtrack_m=" << progress_backtrack_m
                      << " sign_flips=" << progress_sign_flips
                      << " speed_cv_mid=" << speed_cv_mid
                      << " speed_ripple_mid=" << speed_ripple_mid
                      << " speed_steady_ratio_mid=" << speed_steady_ratio_mid
                      << " speed_steady_ratio_req=" << steady_ratio_req
                      << " speed_trough_density_mid=" << speed_trough_density_mid
                      << " limits=(" << path_ratio_limit
                      << "," << cart_backtrack_limit_m
                      << "," << cart_sign_flips_max
                      << "," << cart_speed_cv_mid_max
                      << "," << steady_ratio_req
                      << "," << cart_speed_ripple_mid_max
                      << "," << cart_speed_trough_density_mid_max
                      << ") short_segment_relax=" << (short_segment_relax ? 1 : 0)
                      << "\n";
        }
        return true;
    };

    if (use_main_planner) {
        robot::Case102PlannerConfig planner_cfg{};
        const bool strict_protocol =
            getenv_bool("CASE102_REPLAY_STRICT_PROTOCOL", true);
        const bool strict_line_mode =
            strict_protocol || strict_line_only;
        planner_cfg.strict_protocol_enable = strict_protocol;
        planner_cfg.strict_line_mode = strict_line_mode;
        planner_cfg.strict_require_global_lookahead = true;
        planner_cfg.strict_disable_segmented = false;
        planner_cfg.strict_force_disable_segmented = false;
        planner_cfg.segmented_completion_enable = true;
        planner_cfg.segmented_step_fallback = false;
        planner_cfg.force_segmented_near_singular = false;
        planner_cfg.require_full_scale = translation_only_request;
        planner_cfg.disable_approach_fallback =
            disallow_approach_fallback_non_singular;
        planner_cfg.singular_q5_abs_rad = singular_q5_abs_rad;
        planner_cfg.cart_line_dev_limit_m = cart_line_dev_limit_m;
        planner_cfg.cart_end_offaxis_limit_m = cart_end_offaxis_limit_m;
        planner_cfg.cart_end_err_limit_m = cart_end_err_limit_m;
        planner_cfg.cart_path_ratio_max = cart_path_ratio_max;
        planner_cfg.cart_progress_backtrack_limit_m = cart_backtrack_limit_m;
        planner_cfg.cart_progress_sign_flips_max = cart_sign_flips_max;
        planner_cfg.cart_speed_cv_mid_max = cart_speed_cv_mid_max;
        planner_cfg.cart_speed_ripple_mid_max = cart_speed_ripple_mid_max;
        planner_cfg.cart_speed_trough_density_mid_max =
            cart_speed_trough_density_mid_max;
        const double replay_speed_scale =
            std::clamp(getenv_double("CASE102_REPLAY_SPEED_SCALE", 0.20), 0.10, 1.0);
        planner_cfg.plan_budget_ms = std::clamp(
            1000.0 * getenv_double("CASE102_REPLAY_PLAN_BUDGET_S", 6.0), 200.0, 12000.0);
        planner_cfg.plan_budget_singular_ms = std::clamp(
            1000.0 * getenv_double("CASE102_REPLAY_PLAN_BUDGET_SINGULAR_S", 6.0),
            200.0, 12000.0);
        planner_cfg.strict_budget_cap_ms = std::clamp(
            1000.0 * getenv_double("CASE102_REPLAY_STRICT_BUDGET_CAP_S", 8.0),
            200.0, 12000.0);

        robot::Case102Planner planner(&arm, planner_cfg);
        robot::TimedJointTrajectory combined_traj;
        bool have_combined = false;
        auto append_segment = [&](const robot::TimeParameterizationResult& tr) {
            if (!tr.ok || tr.trajectory.points.empty()) {
                return false;
            }
            if (!have_combined) {
                combined_traj = tr.trajectory;
                have_combined = true;
                return true;
            }
            const double t_off = combined_traj.total_time_s;
            for (std::size_t i = 1; i < tr.trajectory.points.size(); ++i) {
                robot::TimedJointTrajectoryPoint p = tr.trajectory.points[i];
                p.time_from_start_s += t_off;
                combined_traj.points.push_back(std::move(p));
            }
            // Keep Ruckig segment metadata consistent with concatenated points.
            // For an N-point trajectory there must be exactly N-1 segments.
            if (combined_traj.backend == robot::TimeParameterizationBackend::Ruckig &&
                tr.trajectory.backend == robot::TimeParameterizationBackend::Ruckig &&
                !combined_traj.ruckig_segments.empty() &&
                !tr.trajectory.ruckig_segments.empty()) {
                combined_traj.ruckig_segments.insert(combined_traj.ruckig_segments.end(),
                                                     tr.trajectory.ruckig_segments.begin(),
                                                     tr.trajectory.ruckig_segments.end());
            } else if (combined_traj.backend == robot::TimeParameterizationBackend::Ruckig) {
                // Fall back to point-only interpolation path if any segment metadata is missing.
                combined_traj.ruckig_segments.clear();
            }
            combined_traj.total_time_s = t_off + tr.trajectory.total_time_s;
            if (combined_traj.backend == robot::TimeParameterizationBackend::Ruckig &&
                !combined_traj.ruckig_segments.empty() &&
                combined_traj.ruckig_segments.size() + 1 != combined_traj.points.size()) {
                std::cout << "[SimDiag][case102_replay] warn combine_ruckig_mismatch"
                          << " points=" << combined_traj.points.size()
                          << " segments=" << combined_traj.ruckig_segments.size()
                          << " -> clear_segments_for_sampling\n";
                combined_traj.ruckig_segments.clear();
            }
            return true;
        };

        ok = false;
        for (int seg_idx = 0; seg_idx < max_segments; ++seg_idx) {
            Eigen::VectorXd delta_remaining = pose_target_requested - pose_plan_start;
            if (translation_only_request) {
                delta_remaining.tail<3>().setZero();
            }
            const double remain_m = delta_remaining.head<3>().norm();
            if (translation_only_request && remain_m <= accum_done_tol_m) {
                ok = true;
                break;
            }

            robot::Case102PlanRequest req;
            req.q_current_hw = q_plan_start;
            req.pose_current = pose_plan_start;
            req.base_delta = delta_remaining;
            req.allow_joint_fallback = allow_movej_fallback;
            req.hmi_stable_policy = true;
            req.speed_scale = replay_speed_scale;

            robot::Case102PlanResult plan_out;
            if (!planner.PlanOnly(req, false, &plan_out) || !plan_out.enqueue_ok) {
                break;
            }
            if (!plan_out.has_preplanned_time_result ||
                !plan_out.preplanned_time_result.ok) {
                std::cout << "[SimDiag][case102_replay] reject_no_preplanned_time_result"
                          << " path=" << plan_out.selected_path
                          << " seg_idx=" << seg_idx << "\n";
                break;
            }
            const std::string seg_tag =
                std::string("[case102]PlanOnly_seg") + std::to_string(seg_idx);
            if (!translation_cartesian_audit_ok(plan_out.preplanned_time_result,
                                                pose_plan_start,
                                                plan_out.pose_target_exec,
                                                seg_tag,
                                                true)) {
                break;
            }
            if (!append_segment(plan_out.preplanned_time_result)) {
                break;
            }

            selected_path = plan_out.selected_path;
            selected_scale = plan_out.selected_scale;
            ++planned_segments;
            q_goal_hw = plan_out.q_goal_hw;
            pose_target_executed = plan_out.pose_target_exec;
            q_plan_start = q_goal_hw;
            pose_plan_start = pose_target_executed;
        }

        // Single-shot mode (max_segments==1) may finish without re-entering the loop,
        // so evaluate completion explicitly here.
        if (!ok && planned_segments > 0) {
            Eigen::VectorXd delta_final = pose_target_requested - pose_plan_start;
            if (translation_only_request) {
                delta_final.tail<3>().setZero();
            }
            const double remain_m = delta_final.head<3>().norm();
            std::cout << "[SimDiag][case102_replay] completion_check"
                      << " planned_segments=" << planned_segments
                      << " remain_m=" << remain_m
                      << " translation_only_req=" << (translation_only_request ? 1 : 0)
                      << " delta_final_norm=" << delta_final.norm()
                      << "\n";
            if (translation_only_request) {
                if (remain_m <= accum_done_tol_m + 1e-9) {
                    ok = true;
                } else {
                    std::cout << "[SimDiag][case102_replay] reject_incomplete_translation"
                              << " remain_m=" << remain_m
                              << " tol_m=" << accum_done_tol_m
                              << " planned_segments=" << planned_segments
                              << "\n";
                }
            } else {
                if (delta_final.norm() <= 1e-6) {
                    ok = true;
                }
            }
        }

        if (ok && have_combined) {
            selected_time_result.ok = true;
            selected_time_result.trajectory = std::move(combined_traj);
            selected_time_result.report.ok = true;
            selected_time_result.report.total_time_s =
                selected_time_result.trajectory.total_time_s;
            selected_time_result.report.num_output_points =
                static_cast<int>(selected_time_result.trajectory.points.size());
            if (selected_time_result.trajectory.backend == robot::TimeParameterizationBackend::Ruckig &&
                !selected_time_result.trajectory.ruckig_segments.empty() &&
                selected_time_result.trajectory.ruckig_segments.size() + 1 !=
                    selected_time_result.trajectory.points.size()) {
                std::cout << "[SimDiag][case102_replay] warn replay_ruckig_mismatch"
                          << " points=" << selected_time_result.trajectory.points.size()
                          << " segments=" << selected_time_result.trajectory.ruckig_segments.size()
                          << " -> clear_segments_for_sampling\n";
                selected_time_result.trajectory.ruckig_segments.clear();
            }
            selected_time_result_valid = true;
            if (!translation_cartesian_audit_ok(selected_time_result,
                                                pose_start,
                                                pose_target_requested,
                                                "[case102]PlanOnly_combined",
                                                false)) {
                ok = false;
                selected_time_result_valid = false;
            }
        } else {
            selected_time_result_valid = false;
        }
    } else {
    for (int seg_idx = 0; seg_idx < max_segments; ++seg_idx) {
        Eigen::VectorXd delta_remaining = pose_target_requested - pose_plan_start;
        if (translation_only_request) {
            delta_remaining.tail<3>().setZero();
        }
        const double remaining_xyz_m = delta_remaining.head<3>().norm();
        if (translation_only_request && remaining_xyz_m <= accum_done_tol_m) {
            break;
        }

        std::vector<double> ordered_scales(try_scales.begin(), try_scales.end());
        if (scale_hint > 0.0) {
            if (translation_only_request && scale_hint < 0.35) {
                const double raw_cap = std::max(scale_hint * 1.6, scale_hint + 0.05);
                std::vector<double> capped;
                capped.reserve(ordered_scales.size());
                for (double s : ordered_scales) {
                    if (s <= raw_cap + 1e-9) capped.push_back(s);
                }
                if (!capped.empty()) ordered_scales = std::move(capped);
            }
            const double min_scale = *std::min_element(ordered_scales.begin(), ordered_scales.end());
            const double max_scale = *std::max_element(ordered_scales.begin(), ordered_scales.end());
            std::vector<double> ordered;
            ordered.reserve(ordered_scales.size());
            std::vector<bool> used(ordered_scales.size(), false);
            const auto try_pick_nearest = [&](double target) {
                int best_idx = -1;
                double best_err = std::numeric_limits<double>::infinity();
                for (std::size_t i = 0; i < ordered_scales.size(); ++i) {
                    if (used[i]) continue;
                    const double err = std::abs(ordered_scales[i] - target);
                    if (err < best_err) {
                        best_err = err;
                        best_idx = static_cast<int>(i);
                    }
                }
                if (best_idx >= 0) {
                    used[static_cast<std::size_t>(best_idx)] = true;
                    ordered.push_back(ordered_scales[static_cast<std::size_t>(best_idx)]);
                }
            };

            static const std::array<double, 9> kHintFactors{
                {1.6, 1.4, 1.25, 1.1, 1.0, 0.9, 0.8, 0.7, 0.6}};
            for (double factor : kHintFactors) {
                const double target = std::clamp(scale_hint * factor, min_scale, max_scale);
                try_pick_nearest(target);
            }
            std::vector<double> remaining;
            for (std::size_t i = 0; i < ordered_scales.size(); ++i) {
                if (!used[i]) remaining.push_back(ordered_scales[i]);
            }
            std::sort(remaining.begin(), remaining.end(), std::greater<double>());
            ordered.insert(ordered.end(), remaining.begin(), remaining.end());
            ordered_scales = std::move(ordered);
        }

        bool seg_ok = false;
        for (double scale : ordered_scales) {
            const Eigen::VectorXd pose_try = pose_plan_start + delta_remaining * scale;

            auto try_regular = [&]() -> bool {
                RobotArm::PlanReport rep;
                robot::TimeParameterizationResult time_result;
                const bool ok_local = arm.SelfTest_MoveL(q_plan_start, pose_try, nullptr, &rep, &time_result);
                const std::string tag = "[case102]MoveL_seg" + std::to_string(seg_idx) + "_s" + std::to_string(scale);
                PrintPlanSummary(tag.c_str(), rep);
                if (!ok_local) return false;
                const bool near_singular_here =
                    q_plan_start.size() == 6 && std::isfinite(q_plan_start[4]) &&
                    (std::abs(q_plan_start[4]) <= singular_q5_abs_rad);
                const bool approach_fallback_used =
                    (rep.reason.find("ok_via_approach_pose") != std::string::npos);
                if (translation_only_request &&
                    disallow_approach_fallback_non_singular &&
                    approach_fallback_used &&
                    !near_singular_here) {
                    std::cout << "[SimDiag][case102_replay] reject_approach_fallback_non_singular"
                              << " tag=" << tag
                              << " |q5|=" << std::abs(q_plan_start[4])
                              << " threshold=" << singular_q5_abs_rad << "\n";
                    return false;
                }
                const Eigen::VectorXd q_end_hw = extract_q_end_hw(time_result, q_plan_start);
                const Eigen::VectorXd pose_end_hw = extract_pose_end_hw(q_end_hw, pose_try);
                if (!segment_progress_ok(q_plan_start, pose_plan_start, pose_try, q_end_hw, pose_end_hw)) {
                    return false;
                }
                if (!translation_cartesian_audit_ok(time_result, pose_plan_start, pose_try, tag, false)) {
                    return false;
                }
                q_goal_hw = q_end_hw;
                pose_target_executed = pose_end_hw;
                selected_path = "MoveL";
                selected_scale = scale;
                selected_time_result = time_result;
                selected_time_result_valid = time_result.ok;
                return true;
            };
            auto try_fast = [&]() -> bool {
                RobotArm::PlanReport rep;
                robot::TimeParameterizationResult time_result;
                const bool ok_local =
                    arm.SelfTest_MoveL_IndustrialFast(q_plan_start, pose_try, nullptr, &rep, &time_result);
                const std::string tag = "[case102]MoveLFast_seg" + std::to_string(seg_idx) + "_s" + std::to_string(scale);
                PrintPlanSummary(tag.c_str(), rep);
                if (!ok_local) return false;
                const bool near_singular_here =
                    q_plan_start.size() == 6 && std::isfinite(q_plan_start[4]) &&
                    (std::abs(q_plan_start[4]) <= singular_q5_abs_rad);
                const bool approach_fallback_used =
                    (rep.reason.find("ok_via_approach_pose") != std::string::npos);
                if (translation_only_request &&
                    disallow_approach_fallback_non_singular &&
                    approach_fallback_used &&
                    !near_singular_here) {
                    std::cout << "[SimDiag][case102_replay] reject_approach_fallback_non_singular"
                              << " tag=" << tag
                              << " |q5|=" << std::abs(q_plan_start[4])
                              << " threshold=" << singular_q5_abs_rad << "\n";
                    return false;
                }
                const Eigen::VectorXd q_end_hw = extract_q_end_hw(time_result, q_plan_start);
                const Eigen::VectorXd pose_end_hw = extract_pose_end_hw(q_end_hw, pose_try);
                if (!segment_progress_ok(q_plan_start, pose_plan_start, pose_try, q_end_hw, pose_end_hw)) {
                    return false;
                }
                if (!translation_cartesian_audit_ok(time_result, pose_plan_start, pose_try, tag, false)) {
                    return false;
                }
                q_goal_hw = q_end_hw;
                pose_target_executed = pose_end_hw;
                selected_path = "MoveL_IndustrialFast";
                selected_scale = scale;
                selected_time_result = time_result;
                selected_time_result_valid = time_result.ok;
                return true;
            };

            if (translation_only_request && translation_prefer_regular) {
                seg_ok = try_regular() || try_fast();
            } else {
                seg_ok = try_fast() || try_regular();
            }
            if (seg_ok) {
                break;
            }
        }

        if (!seg_ok && seg_idx == 0 && allow_movej_fallback) {
            for (double scale : ordered_scales) {
                const Eigen::VectorXd pose_try = pose_plan_start + delta_remaining * scale;
                const pinocchio::SE3 target_tcp(RpyXYZToR(pose_try.tail<3>()), pose_try.head<3>());

                Eigen::VectorXd q_goal_try = q_plan_start;
                RobotArm::PlanReport ik_rep;
                const bool ik_ok = arm.Debug_SolveIK_TcpSE3(q_plan_start, target_tcp, &q_goal_try, &ik_rep);
                const std::string ik_tag = "[case102]IK_seg" + std::to_string(seg_idx) + "_s" + std::to_string(scale);
                PrintPlanSummary(ik_tag.c_str(), ik_rep);
                if (!(ik_ok && q_goal_try.size() == 6 && q_goal_try.allFinite())) {
                    continue;
                }
                const Eigen::VectorXd pose_end_hw = extract_pose_end_hw(q_goal_try, pose_try);
                if (!segment_progress_ok(q_plan_start, pose_plan_start, pose_try, q_goal_try, pose_end_hw)) {
                    continue;
                }

                RobotArm::PlanReport movej_rep;
                const bool movej_ok = arm.SelfTest_MoveJ(q_plan_start, q_goal_try, nullptr, &movej_rep);
                const std::string movej_tag = "[case102]MoveJ_seg" + std::to_string(seg_idx) + "_s" + std::to_string(scale);
                PrintPlanSummary(movej_tag.c_str(), movej_rep);
                if (!movej_ok) continue;

                seg_ok = true;
                q_goal_hw = q_goal_try;
                pose_target_executed = pose_end_hw;
                selected_path = "IK+MoveJ(fallback)";
                selected_scale = scale;
                break;
            }
        }

        if (!seg_ok) {
            break;
        }

        ok = true;
        ++planned_segments;
        q_plan_start = q_goal_hw;
        pose_plan_start = pose_target_executed;
        scale_hint = std::clamp(selected_scale, 0.05, 1.0);
        if (selected_path.find("fallback") != std::string::npos) {
            break;
        }
    }
    }

    if (ok && translation_only_request) {
        Eigen::VectorXd delta_final = pose_target_requested - pose_target_executed;
        delta_final.tail<3>().setZero();
        const double remain_m = delta_final.head<3>().norm();
        if (remain_m > accum_done_tol_m + 1e-9) {
            ok = false;
            std::cout << "[SimDiag][case102_replay] reject_incomplete_translation"
                      << " remain_m=" << remain_m
                      << " tol_m=" << accum_done_tol_m
                      << " planned_segments=" << planned_segments
                      << " selected_scale_last=" << selected_scale
                      << "\n";
        }
    }

    std::cout << "[SimDiag][case102_replay] ok=" << (ok ? 1 : 0)
              << " path=" << selected_path
              << " scale=" << selected_scale
              << " planned_segments=" << planned_segments
              << " pose_target_req=" << pose_target_requested.transpose()
              << " pose_target_exec=" << pose_target_executed.transpose()
              << " q_goal_hw=" << q_goal_hw.transpose()
              << "\n";
    if (ok && selected_time_result_valid) {
        const char* replay_case = "case102_replay";
        const char* replay_test = "MoveL_replay";
        ExportTrajectoryTraceCsv(trace_dir,
                                 replay_case,
                                 replay_test,
                                 arm,
                                 selected_time_result,
                                 std::max(0.002, trace_dt_s * 0.5));
        ExportTrajectoryKnotCsv(trace_dir, replay_case, replay_test, selected_time_result);
        ExportTrajectorySegmentShapeCsv(trace_dir, replay_case, replay_test, arm, selected_time_result);
    }
    return ok;
}

static bool RunOneMoveC(RobotArm& arm,
                        const Eigen::VectorXd& q_start_hw,
                        const Eigen::VectorXd& via_pose,
                        const Eigen::VectorXd& pose_target,
                        const char* tag,
                        RobotArm::PlanReport* rep_out = nullptr,
                        robot::TimeParameterizationResult* time_result_out = nullptr,
                        bool override_ik_mode = false,
                        robot::IkTaskMode ik_mode_override = robot::IkTaskMode::Full6D)
{
    Eigen::MatrixXd q_traj;
    RobotArm::PlanReport rep;
    const bool ok = arm.SelfTest_MoveC(q_start_hw,
                                       via_pose,
                                       pose_target,
                                       &q_traj,
                                       &rep,
                                       time_result_out,
                                       override_ik_mode,
                                       ik_mode_override);
    PrintPlanSummary(tag, rep);
    if (q_traj.cols() > 0) {
        PrintJointPathOscillationSummary(tag, q_traj);
    }
    if (rep_out) *rep_out = rep;
    return ok;
}

static bool FindReachableMoveCArc(RobotArm& arm,
                                  const Eigen::VectorXd& q_start_hw,
                                  const Eigen::VectorXd& q_via_base,
                                  const Eigen::VectorXd& q_end_base,
                                  Eigen::VectorXd* via_pose_out,
                                  Eigen::VectorXd* end_pose_out,
                                  double* scale_out) {
    if (via_pose_out == nullptr || end_pose_out == nullptr) {
        return false;
    }

    const int timeout_ms = std::max(200, getenv_int("SIMDIAG_MOVEC_ARC_SEARCH_TIMEOUT_MS", 3500));
    const bool arc_diag_log = getenv_bool("SIMDIAG_MOVEC_ARC_DIAG_LOG", false);
    const auto t_search_begin = std::chrono::steady_clock::now();
    const Eigen::VectorXd dq_via = q_via_base - q_start_hw;
    const Eigen::VectorXd dq_end = q_end_base - q_start_hw;
    const double scales[] = {1.0, 0.85, 0.70, 0.55, 0.40, 0.30};
    for (double scale : scales) {
        const double elapsed_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t_search_begin).count();
        if (elapsed_ms > static_cast<double>(timeout_ms)) {
            if (arc_diag_log) {
                std::cout << "[SimDiag][MoveC_LongArc] search_timeout_ms=" << timeout_ms
                          << " elapsed_ms=" << elapsed_ms << "\n" << std::flush;
            }
            break;
        }

        if (arc_diag_log) {
            std::cout << "[SimDiag][MoveC_LongArc] try_scale=" << scale
                      << " elapsed_ms=" << elapsed_ms << "\n" << std::flush;
        }

        const Eigen::VectorXd q_via = q_start_hw + scale * dq_via;
        const Eigen::VectorXd q_end = q_start_hw + scale * dq_end;
        const Eigen::VectorXd via_pose = arm.Where_Is_Tool(q_via);
        const Eigen::VectorXd end_pose = arm.Where_Is_Tool(q_end);
        RobotArm::PlanReport rep;
        if (arm.SelfTest_MoveC(q_start_hw, via_pose, end_pose, nullptr, &rep)) {
            *via_pose_out = via_pose;
            *end_pose_out = end_pose;
            if (scale_out) {
                *scale_out = scale;
            }
            return true;
        }
    }
    if (arc_diag_log) {
        const double elapsed_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t_search_begin).count();
        std::cout << "[SimDiag][MoveC_LongArc] search_failed elapsed_ms=" << elapsed_ms
                  << "\n" << std::flush;
    }
    return false;
}

static Eigen::VectorXd SampleUniform6(std::mt19937& rng, const Eigen::VectorXd& lo, const Eigen::VectorXd& hi) {
    std::uniform_real_distribution<double> unif(0.0, 1.0);
    Eigen::VectorXd q(6);
    for (int i = 0; i < 6; ++i) {
        const double a = unif(rng);
        q[i] = (1.0 - a) * lo[i] + a * hi[i];
    }
    return q;
}


static bool RunIKWorkspaceByReachablePose(RobotArm& arm, const Config& cfg, const Case& cs) {
    const bool enabled = cfg.ik_workspace || getenv_bool("SIMDIAG_IK_WORKSPACE", false);
    if (!enabled) return true;

    const int samples = std::max(50, getenv_int("SIMDIAG_IK_WS_RANDOM_SAMPLES", cfg.ik_ws_random_samples));
    const int max_print = std::max(10, getenv_int("SIMDIAG_IK_WS_MAX_PRINT", 20));
    const double dq_sigma = std::max(1e-6, getenv_double("SIMDIAG_IK_WS_LOCAL_DQ_SIGMA", 0.06));
    const double dq_clip  = std::max(1e-6, getenv_double("SIMDIAG_IK_WS_LOCAL_DQ_CLIP", 0.12));
    const double movel_max_dist = std::max(1e-6, getenv_double("SIMDIAG_IK_WS_MOVEL_MAX_DIST", 0.05)); // m
    const double movel_max_ang  = std::max(1e-6, getenv_double("SIMDIAG_IK_WS_MOVEL_MAX_ANG", 0.20));  // rad
    const double vaj_allow = std::max(0.1, getenv_double("SIMDIAG_IK_WS_VAJ_ALLOW", 1.0));
    const double tol_pos = cfg.ik_ws_tol_pos_m;
    const double tol_rot = cfg.ik_ws_tol_rot_rad;

    std::cout << "[SimDiag][IKWorkspace] mode=reachable_by_fk samples=" << samples
              << " tol_pos=" << tol_pos
              << " tol_rot=" << tol_rot
              << " dq_sigma=" << dq_sigma
              << " movel_max_dist=" << movel_max_dist
              << " movel_max_ang=" << movel_max_ang
              << " vaj_allow=" << vaj_allow
              << "\n";

    // Sampling range: prefer cfg qmin/qmax if provided, else around q_start.
    Eigen::VectorXd qlo = cs.q_start_hw, qhi = cs.q_start_hw;
    if (cfg.qmin_hw.size() == 6 && cfg.qmax_hw.size() == 6) {
        qlo = cfg.qmin_hw;
        qhi = cfg.qmax_hw;
    } else {
        // conservative local box
        qlo = cs.q_start_hw.array() - 0.8;
        qhi = cs.q_start_hw.array() + 0.8;
    }

    std::mt19937 rng(12345);
    std::normal_distribution<double> gauss(0.0, 1.0);

    int ik_pass = 0, ik_fail = 0;
    int movel_pass = 0, movel_fail = 0;
    int printed = 0;

    for (int k = 0; k < samples; ++k) {
        // 1) Pick a reachable target by sampling q_true_hw and converting to MODEL, then using MODEL FK.
        Eigen::VectorXd q_true_hw = SampleUniform6(rng, qlo, qhi);
        const Eigen::VectorXd q_true_model = arm.HwToModel(q_true_hw);
        const pinocchio::SE3 T_tgt = arm.fkTool(q_true_model);
        Eigen::VectorXd pose_tgt = arm.Where_Is_Tool(q_true_hw);  // for printing only (HW space)

        // 2) IK-only test (MODEL self-consistent): seed near the true solution (continuation-like), then solve to T_tgt.
        Eigen::VectorXd q_seed_model = q_true_model;
        for (int i = 0; i < 6; ++i) {
            const double d = std::max(-dq_clip, std::min(dq_clip, dq_sigma * gauss(rng)));
            q_seed_model[i] += d;
        }

        Eigen::VectorXd q_sol_model = q_seed_model;
        double best_pos = 0.0, best_rot = 0.0;
        const bool ik_ok = arm.ikDLS(T_tgt, q_sol_model, q_true_model, &best_pos, &best_rot);

        // Verify by MODEL FK
        const pinocchio::SE3 T_chk = arm.fkTool(q_sol_model);
        const pinocchio::SE3 Terr = T_chk.inverse() * T_tgt;
        const double pos_err = Terr.translation().norm();
        const double rot_err = pinocchio::log3(Terr.rotation()).norm();

        if (ik_ok && pos_err <= tol_pos && rot_err <= tol_rot) {
            ik_pass++;
        } else {
            ik_fail++;
            if (printed < max_print) {
                printed++;
                std::cout << "[SimDiag][IKWorkspace][IK_FAIL] k=" << k
                          << " reason=" << (ik_ok ? "not_within_tol" : "ik_failed")
                          << " pos_err=" << pos_err
                          << " rot_err=" << rot_err << std::endl;

                // Print in HW for operator readability
                const Eigen::VectorXd q_seed_hw = arm.ModelToHw(q_seed_model);
                const Eigen::VectorXd q_sol_hw  = arm.ModelToHw(q_sol_model);
                PrintVecLine("  q_seed_hw", q_seed_hw);
                PrintVecLine("  q_true_hw", q_true_hw);
                PrintVecLine("  q_sol_hw",  q_sol_hw);
                PrintVecLine("  pose_target", pose_tgt);
            }
        }

        // 3) MoveL(Local-FKPAIR) test:
        // IMPORTANT: Use SE3 directly (FK(q_next_model)) to avoid Euler singularities / wrap in pose-vector conversions.

        // IMPORTANT: Use SE3 directly (FK(q_next)) to avoid Euler singularities / wrap in pose-vector conversions.
        Eigen::VectorXd q_next_hw = q_true_hw;
        for (int i = 0; i < 6; ++i) {
            const double d = std::max(-dq_clip, std::min(dq_clip, dq_sigma * gauss(rng)));
            q_next_hw[i] += d;
        }
        for (int i = 0; i < 6; ++i) q_next_hw[i] = std::min(std::max(q_next_hw[i], qlo[i]), qhi[i]);
        const Eigen::VectorXd q_next_model = arm.HwToModel(q_next_hw);
        const pinocchio::SE3 T_next = arm.fkTool(q_next_model);

        // Reject too-large local moves (we want to validate local performance inside reachable workspace).
        const Eigen::Vector3d dp = (T_next.translation() - T_tgt.translation());
        const double dist = dp.norm();
        const double ang = pinocchio::log3(T_tgt.rotation().transpose() * T_next.rotation()).norm();
        if (dist <= movel_max_dist && ang <= movel_max_ang) {
            RobotArm::Segment seg;
            const bool ml_ok = arm.planMoveL(q_true_model, T_next, seg);
            bool ml_accept = ml_ok;
            if (ml_ok) {
                // VAJ limits check
                if (seg.max_v_ratio > vaj_allow || seg.max_a_ratio > vaj_allow || seg.max_j_ratio > vaj_allow) {
                    ml_accept = false;
                }
                // terminal error check (FK of last sample)
                if (!seg.samples_hw.empty()) {
                    Eigen::VectorXd q_end(6);
                    for (int i = 0; i < 6; ++i) q_end[i] = seg.samples_hw.back()[i];
                    const pinocchio::SE3 T_end = arm.Debug_GetTcpSE3_FromHw(q_end);
                    const double pos_err = (T_end.translation() - T_next.translation()).norm();
                    const double rot_err = pinocchio::log3(T_end.rotation().transpose() * T_next.rotation()).norm();
                    if (!(pos_err <= tol_pos && rot_err <= tol_rot)) ml_accept = false;
                }
            }

            if (ml_accept) movel_pass++; else movel_fail++;
            if (!ml_accept && printed < max_print) {
                printed++;
                std::cout << "[SimDiag][IKWorkspace][MOVEL_FAIL] k=" << k
                          << " reason=" << (ml_ok ? "constraints_or_terminal_error" : "planMoveL_failed")
                          << " dist=" << dist << " ang=" << ang
                          << " v/a/j=" << seg.max_v_ratio << "/" << seg.max_a_ratio << "/" << seg.max_j_ratio
                          << "\n";
                PrintVecLine("  q_start_hw", q_true_hw);
                PrintVecLine("  q_goal_hw", q_next_hw);
            }
        }
    }

    std::cout << "[SimDiag][IKWorkspace] IK_pass=" << ik_pass << " IK_fail=" << ik_fail
              << " MoveL_pass=" << movel_pass << " MoveL_fail=" << movel_fail << "\n";

    // Keep IK and local MoveL health visible as separate rows to avoid
    // hiding local-planning regressions behind IK-only pass/fail logic.
    RobotArm::PlanReport ik_rep;
    ik_rep.ok = (ik_fail == 0);
    ik_rep.reason = ik_rep.ok ? "ok" : "ik_workspace_failed";
    ik_rep.time_backend = arm.Get_Time_Parameterization_Backend_Name();
    AuditCounters ik_counters;
    ik_counters.attempted = samples;
    ik_counters.total = samples;
    ik_counters.pass = ik_pass;
    ik_counters.fail = ik_fail;
    AppendCsvRow(cfg.csv_path, cs.name, "IKWorkspace", ik_rep, nullptr, &ik_counters);

    const int movel_total = movel_pass + movel_fail;
    if (movel_total > 0) {
        RobotArm::PlanReport movel_rep;
        movel_rep.ok = (movel_fail == 0);
        movel_rep.reason = movel_rep.ok ? "ok" : "movel_workspace_failed";
        movel_rep.time_backend = arm.Get_Time_Parameterization_Backend_Name();
        AuditCounters movel_counters;
        movel_counters.attempted = movel_total;
        movel_counters.total = movel_total;
        movel_counters.pass = movel_pass;
        movel_counters.fail = movel_fail;
        AppendCsvRow(cfg.csv_path, cs.name, "IKWorkspace_MoveLLocal", movel_rep, nullptr, &movel_counters);
    }

    return (ik_fail == 0 && movel_fail == 0);
}
static bool RunMoveJSweep(RobotArm& arm, const Config& cfg, const Case& cs) {
    const bool enabled = getenv_bool("SIMDIAG_MOVEJ_SWEEP", false);
    if (!enabled) return true;

    const int samples = std::max(10, getenv_int("SIMDIAG_MOVEJ_SWEEP_SAMPLES", 800));
    std::cout << "[SimDiag][MoveJ_Sweep] samples=" << samples << "\n";

    Eigen::VectorXd qlo = cs.q_start_hw, qhi = cs.q_start_hw;
    if (cfg.qmin_hw.size() == 6 && cfg.qmax_hw.size() == 6) {
        qlo = cfg.qmin_hw;
        qhi = cfg.qmax_hw;
    } else {
        qlo = cs.q_start_hw.array() - 1.0;
        qhi = cs.q_start_hw.array() + 1.0;
    }

    std::mt19937 rng(20260225);
    int pass = 0, fail = 0, printed = 0;
    SmoothnessAccumulator smoothness_acc;
    for (int k = 0; k < samples; ++k) {
        Eigen::VectorXd q0 = SampleUniform6(rng, qlo, qhi);
        Eigen::VectorXd q1 = SampleUniform6(rng, qlo, qhi);

        Eigen::MatrixXd q_traj;
        RobotArm::PlanReport rep;
        robot::TimeParameterizationResult time_result;
        const bool ok = arm.SelfTest_MoveJ(q0, q1, &q_traj, &rep, &time_result);
        if (ok) {
            pass++;
            SmoothnessMetrics sm;
            std::string smooth_error;
            if (ComputeSmoothnessMetrics(arm, time_result, std::max(0.002, cfg.dt * 0.5), &sm, &smooth_error)) {
                smoothness_acc.Add(sm);
            }
        }
        else {
            fail++;
            if (printed++ < 10) {
                std::cout << "[SimDiag][MoveJ_Sweep][FAIL] k=" << k << " reason=" << rep.reason << "\n";
                PrintVecLine("  q0", q0);
                PrintVecLine("  q1", q1);
            }
        }
    }
    std::cout << "[SimDiag][MoveJ_Sweep] pass=" << pass << " fail=" << fail << "\n";
    RobotArm::PlanReport rep;
    rep.ok = (fail == 0);
    rep.reason = rep.ok ? "ok" : "movej_sweep_failed";
    rep.time_backend = arm.Get_Time_Parameterization_Backend_Name();
    const SmoothnessMetrics agg_smoothness = smoothness_acc.Finalize();
    AuditCounters counters;
    counters.attempted = samples;
    counters.total = samples;
    counters.pass = pass;
    counters.fail = fail;
    AppendCsvRow(cfg.csv_path, cs.name, "MoveJ_Sweep", rep, &agg_smoothness, &counters);
    return (fail == 0);
}

static bool RunPtpGlobalAudit(RobotArm& arm, const Config& cfg, const Case& cs) {
    const bool enabled = cfg.ptp_global_audit || getenv_bool("SIMDIAG_PTP_GLOBAL_AUDIT", false);
    if (!enabled) return true;

    const int samples = std::max(10, getenv_int("SIMDIAG_PTP_GLOBAL_SAMPLES", cfg.ptp_global_samples));
    Eigen::VectorXd qlo = cs.q_start_hw, qhi = cs.q_start_hw;
    if (cfg.qmin_hw.size() == 6 && cfg.qmax_hw.size() == 6) {
        qlo = cfg.qmin_hw;
        qhi = cfg.qmax_hw;
    } else {
        qlo = cs.q_start_hw.array() - 1.0;
        qhi = cs.q_start_hw.array() + 1.0;
    }

    std::mt19937 rng(20260312);
    int pass = 0, fail = 0, printed = 0;
    SmoothnessAccumulator smoothness_acc;
    std::map<std::string, int> failure_reasons;
    AuditSummary summary;
    summary.test_name = "PTP_Global_Audit";

    std::cout << "[SimDiag][PTP_Global_Audit] samples=" << samples << "\n";
    for (int k = 0; k < samples; ++k) {
        const Eigen::VectorXd q0 = SampleUniform6(rng, qlo, qhi);
        const Eigen::VectorXd q1 = SampleUniform6(rng, qlo, qhi);
        RobotArm::PlanReport rep;
        robot::TimeParameterizationResult time_result;
        const bool ok = arm.SelfTest_MoveJ(q0, q1, nullptr, &rep, &time_result);
        if (ok) {
            pass++;
            SmoothnessMetrics sm;
            std::string smooth_error;
            if (ComputeSmoothnessMetrics(arm, time_result, std::max(0.002, cfg.dt * 0.5), &sm, &smooth_error)) {
                smoothness_acc.Add(sm);
                RecordAuditSample(&summary, MakeAuditBucketName(rep, (q1 - q0).norm()), k, true, rep.reason,
                                  (q1 - q0).norm(), 0.0, q0, q1, Eigen::VectorXd(), rep, &sm);
            }
        } else {
            fail++;
            failure_reasons[rep.reason]++;
            RecordAuditSample(&summary, MakeAuditBucketName(rep, (q1 - q0).norm()), k, false, rep.reason,
                              (q1 - q0).norm(), 0.0, q0, q1, Eigen::VectorXd(), rep, nullptr);
            if (printed++ < 5) {
                std::cout << "[SimDiag][PTP_Global_Audit][FAIL] k=" << k << " reason=" << rep.reason << "\n";
            }
        }
    }

    const SmoothnessMetrics agg_smoothness = smoothness_acc.Finalize();
    std::cout << "[SimDiag][PTP_Global_Audit] pass=" << pass
              << " fail=" << fail
              << " max_abs_dq=" << agg_smoothness.max_abs_dq
              << " p95_abs_dq=" << agg_smoothness.max_abs_dq_p95
              << " p99_abs_dq=" << agg_smoothness.max_abs_dq_p99
              << " max_abs_ddq=" << agg_smoothness.max_abs_ddq
              << " p95_abs_ddq=" << agg_smoothness.max_abs_ddq_p95
              << " p99_abs_ddq=" << agg_smoothness.max_abs_ddq_p99
              << " max_abs_jerk_proxy=" << agg_smoothness.max_abs_jerk_proxy
              << " p95_abs_jerk_proxy=" << agg_smoothness.max_abs_jerk_proxy_p95
              << " p99_abs_jerk_proxy=" << agg_smoothness.max_abs_jerk_proxy_p99
              << " max_rms_ddq=" << agg_smoothness.rms_ddq
              << " p95_rms_ddq=" << agg_smoothness.rms_ddq_p95
              << " p99_rms_ddq=" << agg_smoothness.rms_ddq_p99
              << " max_rms_jerk_proxy=" << agg_smoothness.rms_jerk_proxy
              << " p95_rms_jerk_proxy=" << agg_smoothness.rms_jerk_proxy_p95
              << " p99_rms_jerk_proxy=" << agg_smoothness.rms_jerk_proxy_p99
              << " max_ddq_peak_density=" << agg_smoothness.ddq_peak_density
              << " p95_ddq_peak_density=" << agg_smoothness.ddq_peak_density_p95
              << " p99_ddq_peak_density=" << agg_smoothness.ddq_peak_density_p99
              << " max_jerk_flip_density=" << agg_smoothness.jerk_sign_flip_density
              << " p95_jerk_flip_density=" << agg_smoothness.jerk_sign_flip_density_p95
              << " p99_jerk_flip_density=" << agg_smoothness.jerk_sign_flip_density_p99
              << "\n";
    for (const auto& [reason, count] : failure_reasons) {
        std::cout << "[SimDiag][PTP_Global_Audit][REASON] count=" << count << " reason=" << reason << "\n";
    }
    PrintAuditBucketSummary(summary);
    WriteAuditBucketCsv(DeriveAuditDetailPath(cfg.csv_path, "__PTP_Global_Audit_buckets"), summary);
    WriteAuditWorstSamplesCsv(DeriveAuditDetailPath(cfg.csv_path, "__PTP_Global_Audit_worst"), summary);

    RobotArm::PlanReport rep;
    rep.ok = (fail == 0);
    rep.reason = rep.ok ? "ok" : "ptp_global_audit_failed";
    rep.time_backend = arm.Get_Time_Parameterization_Backend_Name();
    AuditCounters counters;
    counters.attempted = samples;
    counters.total = samples;
    counters.pass = pass;
    counters.fail = fail;
    AppendCsvRow(cfg.csv_path, cs.name, "PTP_Global_Audit", rep, &agg_smoothness, &counters);
    return (fail == 0);
}

static bool RunMoveJGlobalAudit(RobotArm& arm, const Config& cfg, const Case& cs) {
    const bool enabled = cfg.movej_global_audit || getenv_bool("SIMDIAG_MOVEJ_GLOBAL_AUDIT", false);
    if (!enabled) return true;

    const int samples = std::max(10, getenv_int("SIMDIAG_MOVEJ_GLOBAL_SAMPLES", cfg.movej_global_samples));
    Eigen::VectorXd qlo = cs.q_start_hw, qhi = cs.q_start_hw;
    if (cfg.qmin_hw.size() == 6 && cfg.qmax_hw.size() == 6) {
        qlo = cfg.qmin_hw;
        qhi = cfg.qmax_hw;
    } else {
        qlo = cs.q_start_hw.array() - 1.0;
        qhi = cs.q_start_hw.array() + 1.0;
    }

    std::mt19937 rng(20260314);
    AuditCounters counters;
    int printed = 0;
    SmoothnessAccumulator smoothness_acc;
    std::map<std::string, int> failure_reasons;
    AuditSummary summary;
    summary.test_name = "MoveJ_Global_Audit";

    std::cout << "[SimDiag][MoveJ_Global_Audit] samples=" << samples << "\n";
    for (int k = 0; k < samples; ++k) {
        counters.attempted++;
        const Eigen::VectorXd q0 = SampleUniform6(rng, qlo, qhi);
        const Eigen::VectorXd q1 = SampleUniform6(rng, qlo, qhi);
        const Eigen::VectorXd qmid = SampleMoveJMidpoint(rng, q0, q1, qlo, qhi);

        Eigen::MatrixXd seq(6, 3);
        seq.col(0) = q0;
        seq.col(1) = qmid;
        seq.col(2) = q1;

        RobotArm::PlanReport rep;
        robot::TimeParameterizationResult time_result;
        const bool ok = arm.SelfTest_MoveJSequence(seq, nullptr, &rep, &time_result);
        counters.total++;
        const double span = (qmid - q0).norm() + (q1 - qmid).norm();
        if (ok) {
            counters.pass++;
            SmoothnessMetrics sm;
            std::string smooth_error;
            if (ComputeSmoothnessMetrics(arm, time_result, std::max(0.002, cfg.dt * 0.5), &sm, &smooth_error)) {
                smoothness_acc.Add(sm);
                RecordAuditSample(&summary, MakeAuditBucketName(rep, span), k, true, rep.reason,
                                  span, 0.0, q0, q1, Eigen::VectorXd(), rep, &sm);
            }
        } else {
            counters.fail++;
            failure_reasons[rep.reason]++;
            RecordAuditSample(&summary, MakeAuditBucketName(rep, span), k, false, rep.reason,
                              span, 0.0, q0, q1, Eigen::VectorXd(), rep, nullptr);
            if (printed++ < 5) {
                std::cout << "[SimDiag][MoveJ_Global_Audit][FAIL] k=" << k << " reason=" << rep.reason << "\n";
                PrintVecLine("  q0", q0);
                PrintVecLine("  qmid", qmid);
                PrintVecLine("  q1", q1);
            }
        }
    }

    const SmoothnessMetrics agg_smoothness = smoothness_acc.Finalize();
    std::cout << "[SimDiag][MoveJ_Global_Audit] attempted=" << counters.attempted
              << " total=" << counters.total
              << " pass=" << counters.pass
              << " fail=" << counters.fail
              << " max_abs_dq=" << agg_smoothness.max_abs_dq
              << " p95_abs_dq=" << agg_smoothness.max_abs_dq_p95
              << " p99_abs_dq=" << agg_smoothness.max_abs_dq_p99
              << " max_abs_ddq=" << agg_smoothness.max_abs_ddq
              << " p95_abs_ddq=" << agg_smoothness.max_abs_ddq_p95
              << " p99_abs_ddq=" << agg_smoothness.max_abs_ddq_p99
              << " max_abs_jerk_proxy=" << agg_smoothness.max_abs_jerk_proxy
              << " p95_abs_jerk_proxy=" << agg_smoothness.max_abs_jerk_proxy_p95
              << " p99_abs_jerk_proxy=" << agg_smoothness.max_abs_jerk_proxy_p99
              << " max_rms_ddq=" << agg_smoothness.rms_ddq
              << " p95_rms_ddq=" << agg_smoothness.rms_ddq_p95
              << " p99_rms_ddq=" << agg_smoothness.rms_ddq_p99
              << " max_rms_jerk_proxy=" << agg_smoothness.rms_jerk_proxy
              << " p95_rms_jerk_proxy=" << agg_smoothness.rms_jerk_proxy_p95
              << " p99_rms_jerk_proxy=" << agg_smoothness.rms_jerk_proxy_p99
              << " max_ddq_peak_density=" << agg_smoothness.ddq_peak_density
              << " p95_ddq_peak_density=" << agg_smoothness.ddq_peak_density_p95
              << " p99_ddq_peak_density=" << agg_smoothness.ddq_peak_density_p99
              << " max_jerk_flip_density=" << agg_smoothness.jerk_sign_flip_density
              << " p95_jerk_flip_density=" << agg_smoothness.jerk_sign_flip_density_p95
              << " p99_jerk_flip_density=" << agg_smoothness.jerk_sign_flip_density_p99
              << "\n";
    for (const auto& [reason, count] : failure_reasons) {
        std::cout << "[SimDiag][MoveJ_Global_Audit][REASON] count=" << count << " reason=" << reason << "\n";
    }
    PrintAuditBucketSummary(summary);
    WriteAuditBucketCsv(DeriveAuditDetailPath(cfg.csv_path, "__MoveJ_Global_Audit_buckets"), summary);
    WriteAuditWorstSamplesCsv(DeriveAuditDetailPath(cfg.csv_path, "__MoveJ_Global_Audit_worst"), summary);

    RobotArm::PlanReport rep;
    rep.ok = (counters.fail == 0);
    rep.reason = rep.ok ? "ok" : "movej_global_audit_failed";
    rep.time_backend = arm.Get_Time_Parameterization_Backend_Name();
    AppendCsvRow(cfg.csv_path, cs.name, "MoveJ_Global_Audit", rep, &agg_smoothness, &counters);
    return (counters.fail == 0);
}

static bool RunMoveLGlobalAudit(RobotArm& arm, const Config& cfg, const Case& cs) {
    const bool enabled = cfg.movel_global_audit || getenv_bool("SIMDIAG_MOVEL_GLOBAL_AUDIT", false);
    if (!enabled) return true;

    const int samples = std::max(10, getenv_int("SIMDIAG_MOVEL_GLOBAL_SAMPLES", cfg.movel_global_samples));
    const int trials = std::max(1, getenv_int("SIMDIAG_MOVEL_GLOBAL_TRIALS", cfg.movel_global_trials));
    const int progress_every = std::max(1, getenv_int("SIMDIAG_MOVEL_GLOBAL_PROGRESS_EVERY", 25));
    const double max_runtime_s = std::max(0.0, getenv_double("SIMDIAG_MOVEL_GLOBAL_MAX_RUNTIME_S", 0.0));
    const double dq_sigma = std::max(1e-6, getenv_double("SIMDIAG_MOVEL_GLOBAL_DQ_SIGMA", cfg.movel_global_dq_sigma));
    const double dq_clip = std::max(1e-6, getenv_double("SIMDIAG_MOVEL_GLOBAL_DQ_CLIP", cfg.movel_global_dq_clip));
    const double max_dist = std::max(1e-6, getenv_double("SIMDIAG_MOVEL_GLOBAL_MAX_DIST", cfg.movel_global_max_dist_m));
    const double max_ang = std::max(1e-6, getenv_double("SIMDIAG_MOVEL_GLOBAL_MAX_ANG", cfg.movel_global_max_ang_rad));
    const MoveLMonotonicGateConfig mono_gate = BuildMoveLMonotonicGateConfig();

    Eigen::VectorXd qlo = cs.q_start_hw, qhi = cs.q_start_hw;
    if (cfg.qmin_hw.size() == 6 && cfg.qmax_hw.size() == 6) {
        qlo = cfg.qmin_hw;
        qhi = cfg.qmax_hw;
    } else {
        qlo = cs.q_start_hw.array() - 0.8;
        qhi = cs.q_start_hw.array() + 0.8;
    }

    std::mt19937 rng(20260313);
    std::normal_distribution<double> gauss01(0.0, 1.0);
    AuditCounters counters;
    int printed = 0;
    SmoothnessAccumulator smoothness_acc;
    std::map<std::string, int> failure_reasons;
    int monotonic_warn_count = 0;
    AuditSummary summary;
    summary.test_name = "MoveL_Global_Audit";
    struct MoveLClassAuditState {
        AuditCounters counters{};
        SmoothnessAccumulator smoothness_acc{};
        std::map<std::string, int> failure_reasons{};
        AuditSummary summary{};
    };
    MoveLClassAuditState td_state{};
    MoveLClassAuditState od_state{};
    td_state.summary.test_name = "MoveL_Global_Audit_TranslationDominant";
    od_state.summary.test_name = "MoveL_Global_Audit_OrientationDominantShort";
    auto state_for_class = [&](MoveLMotionClass motion_class) -> MoveLClassAuditState& {
        return (motion_class == MoveLMotionClass::TranslationDominant) ? td_state : od_state;
    };
    AuditDetailedCapture worst_success{};
    AuditDetailedCapture best_success{};
    const auto t_audit_begin = std::chrono::steady_clock::now();
    bool timed_out = false;

    std::cout << "[SimDiag][MoveL_Global_Audit] samples=" << samples
              << " trials=" << trials
              << " dq_sigma=" << dq_sigma
              << " dq_clip=" << dq_clip
              << " max_dist=" << max_dist
              << " max_ang=" << max_ang
              << " progress_every=" << progress_every
              << " max_runtime_s=" << max_runtime_s
              << " monotonic_gate=" << (mono_gate.enabled ? 1 : 0)
              << " monotonic_joints=" << FormatJointList1Based(mono_gate.critical_joints)
              << " monotonic_max_rev=" << mono_gate.max_sign_reversals
              << " monotonic_max_opp=" << mono_gate.max_opposite_sign_steps
              << " monotonic_max_opp_ratio=" << mono_gate.max_opposite_ratio
              << " monotonic_min_active=" << mono_gate.min_active_steps
              << " monotonic_hard_fail=" << (mono_gate.hard_fail ? 1 : 0)
              << "\n" << std::flush;

    for (int k = 0; k < samples; ++k) {
        const double elapsed_s = std::chrono::duration<double>(
            std::chrono::steady_clock::now() - t_audit_begin).count();
        if (max_runtime_s > 0.0 && elapsed_s >= max_runtime_s) {
            timed_out = true;
            std::cout << "[SimDiag][MoveL_Global_Audit][TIMEOUT] elapsed_s=" << elapsed_s
                      << " attempted=" << counters.attempted
                      << " total=" << counters.total
                      << " pass=" << counters.pass
                      << " fail=" << counters.fail
                      << " skipped=" << counters.skipped
                      << "\n" << std::flush;
            break;
        }
        if (k == 0 || ((k + 1) % progress_every) == 0) {
            std::cout << "[SimDiag][MoveL_Global_Audit][PROGRESS] k=" << k
                      << "/" << samples
                      << " attempted=" << counters.attempted
                      << " total=" << counters.total
                      << " pass=" << counters.pass
                      << " fail=" << counters.fail
                      << " skipped=" << counters.skipped
                      << " elapsed_s=" << elapsed_s
                      << "\n" << std::flush;
        }

        counters.attempted++;
        const Eigen::VectorXd q0 = SampleUniform6(rng, qlo, qhi);
        const Eigen::VectorXd q0_model = arm.HwToModel(q0);
        const pinocchio::SE3 T0 = arm.fkTool(q0_model);

        bool found_local_pair = false;
        Eigen::VectorXd pose_target;
        double accepted_dist = 0.0;
        double accepted_ang = 0.0;
        for (int trial = 0; trial < trials; ++trial) {
            Eigen::VectorXd q1 = q0;
            for (int i = 0; i < 6; ++i) {
                const double d = std::max(-dq_clip, std::min(dq_clip, dq_sigma * gauss01(rng)));
                q1[i] = std::min(std::max(q1[i] + d, qlo[i]), qhi[i]);
            }

            const Eigen::VectorXd q1_model = arm.HwToModel(q1);
            const pinocchio::SE3 T1 = arm.fkTool(q1_model);
            const double dist = (T1.translation() - T0.translation()).norm();
            const double ang = pinocchio::log3(T0.rotation().transpose() * T1.rotation()).norm();
            if (dist > max_dist || ang > max_ang) {
                continue;
            }

            pose_target = arm.Where_Is_Tool(q1);
            if (pose_target.size() != 6 || !pose_target.allFinite()) {
                continue;
            }
            accepted_dist = dist;
            accepted_ang = ang;
            found_local_pair = true;
            break;
        }
        if (!found_local_pair) {
            counters.skipped++;
            const RobotArm::PlanReport skipped_rep{};
            RecordAuditSample(&summary, "screening_skipped", k, false, "failed_to_construct_local_pair",
                              0.0, 0.0, q0, Eigen::VectorXd(), Eigen::VectorXd(), skipped_rep, nullptr);
            continue;
        }

        const MoveLMotionClass motion_class = ClassifyMoveLMotionClass(accepted_dist, accepted_ang);
        MoveLClassAuditState& cls_state = state_for_class(motion_class);
        cls_state.counters.attempted++;

        RobotArm::PlanReport rep;
        robot::TimeParameterizationResult time_result;
        const bool plan_ok = arm.SelfTest_MoveL(q0, pose_target, nullptr, &rep, &time_result);
        counters.total++;
        cls_state.counters.total++;

        SmoothnessMetrics sm;
        bool have_sm = false;
        bool sample_ok = plan_ok;
        std::string failure_reason;
        if (!plan_ok) {
            failure_reason = rep.reason.empty() ? "planning_failed" : rep.reason;
        } else {
            std::string smooth_error;
            if (!ComputeSmoothnessMetrics(arm, time_result, std::max(0.002, cfg.dt * 0.5), &sm, &smooth_error)) {
                sample_ok = false;
                failure_reason = "smoothness_metrics_failed: " + smooth_error;
            } else {
                have_sm = true;
                if (mono_gate.enabled && motion_class == MoveLMotionClass::TranslationDominant) {
                    MoveLMonotonicGateResult mono_result;
                    std::string mono_error;
                    if (!EvaluateMoveLMonotonicGate(arm, time_result, mono_gate, &mono_result, &mono_error)) {
                        if (mono_gate.hard_fail) {
                            sample_ok = false;
                            failure_reason = "monotonicity_gate_eval_failed: " + mono_error;
                        } else if (mono_gate.log) {
                            std::cout << "[SimDiag][MoveL_Global_Audit][MONO_GATE_WARN] k=" << k
                                      << " class=" << MoveLMotionClassLabel(motion_class)
                                      << " reason=eval_failed:" << mono_error << "\n";
                        }
                    } else if (!mono_result.pass) {
                        ++monotonic_warn_count;
                        if (mono_gate.hard_fail) {
                            sample_ok = false;
                            failure_reason = mono_result.reason;
                        }
                        if (mono_gate.log || mono_gate.hard_fail) {
                            std::cout << "[SimDiag][MoveL_Global_Audit][MONO_GATE"
                                      << (mono_gate.hard_fail ? "" : "_WARN")
                                      << "] k=" << k
                                      << " class=" << MoveLMotionClassLabel(motion_class)
                                      << " reason=" << mono_result.reason << "\n";
                        }
                    }
                }
            }
        }

        if (sample_ok) {
            rep.ok = true;
            if (rep.reason.empty()) {
                rep.reason = "ok";
            }
            counters.pass++;
            cls_state.counters.pass++;
            smoothness_acc.Add(sm);
            cls_state.smoothness_acc.Add(sm);
            RecordAuditSample(&summary, MakeAuditBucketName(rep, accepted_dist), k, true, rep.reason,
                              accepted_dist, accepted_ang, q0, Eigen::VectorXd(), pose_target, rep, &sm);
            RecordAuditSample(&cls_state.summary, MakeAuditBucketName(rep, accepted_dist), k, true, rep.reason,
                              accepted_dist, accepted_ang, q0, Eigen::VectorXd(), pose_target, rep, &sm);
            const double severity = ComputeAuditSeverity(true, rep, &sm, accepted_dist, accepted_ang);
            if (!worst_success.valid || severity > worst_success.severity) {
                worst_success.valid = true;
                worst_success.sample_idx = k;
                worst_success.severity = severity;
                worst_success.motion_span = accepted_dist;
                worst_success.motion_ang = accepted_ang;
                worst_success.q_start_hw = q0;
                worst_success.pose_target = pose_target;
                worst_success.rep = rep;
                worst_success.sm = sm;
                worst_success.time_result = time_result;
            }
            if (!best_success.valid || severity < best_success.severity) {
                best_success.valid = true;
                best_success.sample_idx = k;
                best_success.severity = severity;
                best_success.motion_span = accepted_dist;
                best_success.motion_ang = accepted_ang;
                best_success.q_start_hw = q0;
                best_success.pose_target = pose_target;
                best_success.rep = rep;
                best_success.sm = sm;
                best_success.time_result = time_result;
            }
        } else {
            rep.ok = false;
            rep.reason = failure_reason.empty() ? "movel_global_sample_failed" : failure_reason;
            counters.fail++;
            failure_reasons[rep.reason]++;
            cls_state.counters.fail++;
            cls_state.failure_reasons[rep.reason]++;
            RecordAuditSample(&summary, MakeAuditBucketName(rep, accepted_dist), k, false, rep.reason,
                              accepted_dist, accepted_ang, q0, Eigen::VectorXd(), pose_target, rep,
                              have_sm ? &sm : nullptr);
            RecordAuditSample(&cls_state.summary, MakeAuditBucketName(rep, accepted_dist), k, false, rep.reason,
                              accepted_dist, accepted_ang, q0, Eigen::VectorXd(), pose_target, rep,
                              have_sm ? &sm : nullptr);
            if (printed++ < 5) {
                std::cout << "[SimDiag][MoveL_Global_Audit][FAIL] k=" << k
                          << " class=" << MoveLMotionClassLabel(motion_class)
                          << " dist=" << accepted_dist
                          << " ang=" << accepted_ang
                          << " reason=" << rep.reason << "\n";
            }
        }
    }

    const SmoothnessMetrics agg_smoothness = smoothness_acc.Finalize();
    std::cout << "[SimDiag][MoveL_Global_Audit] attempted=" << counters.attempted
              << " total=" << counters.total
              << " pass=" << counters.pass
              << " fail=" << counters.fail
              << " skipped=" << counters.skipped
              << " monotonic_warn=" << monotonic_warn_count
              << " timed_out=" << (timed_out ? 1 : 0)
              << " max_abs_dq=" << agg_smoothness.max_abs_dq
              << " p95_abs_dq=" << agg_smoothness.max_abs_dq_p95
              << " p99_abs_dq=" << agg_smoothness.max_abs_dq_p99
              << " max_abs_ddq=" << agg_smoothness.max_abs_ddq
              << " p95_abs_ddq=" << agg_smoothness.max_abs_ddq_p95
              << " p99_abs_ddq=" << agg_smoothness.max_abs_ddq_p99
              << " max_abs_jerk_proxy=" << agg_smoothness.max_abs_jerk_proxy
              << " p95_abs_jerk_proxy=" << agg_smoothness.max_abs_jerk_proxy_p95
              << " p99_abs_jerk_proxy=" << agg_smoothness.max_abs_jerk_proxy_p99
              << " max_rms_ddq=" << agg_smoothness.rms_ddq
              << " p95_rms_ddq=" << agg_smoothness.rms_ddq_p95
              << " p99_rms_ddq=" << agg_smoothness.rms_ddq_p99
              << " max_rms_jerk_proxy=" << agg_smoothness.rms_jerk_proxy
              << " p95_rms_jerk_proxy=" << agg_smoothness.rms_jerk_proxy_p95
              << " p99_rms_jerk_proxy=" << agg_smoothness.rms_jerk_proxy_p99
              << " max_ddq_peak_density=" << agg_smoothness.ddq_peak_density
              << " p95_ddq_peak_density=" << agg_smoothness.ddq_peak_density_p95
              << " p99_ddq_peak_density=" << agg_smoothness.ddq_peak_density_p99
              << " max_jerk_flip_density=" << agg_smoothness.jerk_sign_flip_density
              << " p95_jerk_flip_density=" << agg_smoothness.jerk_sign_flip_density_p95
              << " p99_jerk_flip_density=" << agg_smoothness.jerk_sign_flip_density_p99
              << "\n" << std::flush;
    const SmoothnessMetrics td_smoothness = td_state.smoothness_acc.Finalize();
    const SmoothnessMetrics od_smoothness = od_state.smoothness_acc.Finalize();
    std::cout << "[SimDiag][" << td_state.summary.test_name << "] attempted=" << td_state.counters.attempted
              << " total=" << td_state.counters.total
              << " pass=" << td_state.counters.pass
              << " fail=" << td_state.counters.fail
              << " p99_abs_ddq=" << td_smoothness.max_abs_ddq_p99
              << " p99_abs_jerk_proxy=" << td_smoothness.max_abs_jerk_proxy_p99
              << " p99_critical_joint_reverse_density=" << td_smoothness.critical_joint_reverse_density_p99
              << " p05_tcp_v_lin_plateau_ratio_mid=" << td_smoothness.tcp_v_lin_plateau_ratio_mid_p05
              << "\n" << std::flush;
    std::cout << "[SimDiag][" << od_state.summary.test_name << "] attempted=" << od_state.counters.attempted
              << " total=" << od_state.counters.total
              << " pass=" << od_state.counters.pass
              << " fail=" << od_state.counters.fail
              << " p99_abs_ddq=" << od_smoothness.max_abs_ddq_p99
              << " p99_abs_jerk_proxy=" << od_smoothness.max_abs_jerk_proxy_p99
              << " p99_critical_joint_reverse_density=" << od_smoothness.critical_joint_reverse_density_p99
              << " p05_tcp_v_lin_plateau_ratio_mid=" << od_smoothness.tcp_v_lin_plateau_ratio_mid_p05
              << "\n" << std::flush;
    for (const auto& [reason, count] : failure_reasons) {
        std::cout << "[SimDiag][MoveL_Global_Audit][REASON] count=" << count << " reason=" << reason << "\n";
    }
    for (const auto& [reason, count] : td_state.failure_reasons) {
        std::cout << "[SimDiag][" << td_state.summary.test_name << "][REASON] count=" << count
                  << " reason=" << reason << "\n";
    }
    for (const auto& [reason, count] : od_state.failure_reasons) {
        std::cout << "[SimDiag][" << od_state.summary.test_name << "][REASON] count=" << count
                  << " reason=" << reason << "\n";
    }
    PrintAuditBucketSummary(summary);
    PrintAuditBucketSummary(td_state.summary);
    PrintAuditBucketSummary(od_state.summary);
    WriteAuditBucketCsv(DeriveAuditDetailPath(cfg.csv_path, "__MoveL_Global_Audit_buckets"), summary);
    WriteAuditWorstSamplesCsv(DeriveAuditDetailPath(cfg.csv_path, "__MoveL_Global_Audit_worst"), summary);
    WriteAuditBucketCsv(DeriveAuditDetailPath(cfg.csv_path, "__MoveL_Global_Audit_TranslationDominant_buckets"),
                        td_state.summary);
    WriteAuditWorstSamplesCsv(DeriveAuditDetailPath(cfg.csv_path, "__MoveL_Global_Audit_TranslationDominant_worst"),
                              td_state.summary);
    WriteAuditBucketCsv(DeriveAuditDetailPath(cfg.csv_path, "__MoveL_Global_Audit_OrientationDominantShort_buckets"),
                        od_state.summary);
    WriteAuditWorstSamplesCsv(DeriveAuditDetailPath(cfg.csv_path, "__MoveL_Global_Audit_OrientationDominantShort_worst"),
                              od_state.summary);
    if (worst_success.valid) {
        const std::string sample_path = DeriveAuditDetailPath(cfg.csv_path, "__MoveL_Global_Audit_worst_trace");
        const std::string seg_path = DeriveAuditDetailPath(cfg.csv_path, "__MoveL_Global_Audit_worst_segments");
        const std::string knot_path = DeriveAuditDetailPath(cfg.csv_path, "__MoveL_Global_Audit_worst_knots");
        const std::string shape_path = DeriveAuditDetailPath(cfg.csv_path, "__MoveL_Global_Audit_worst_segment_shape");
        (void)WriteTimeResultSamplesCsv(arm, sample_path, worst_success.time_result, std::max(0.002, cfg.dt * 0.5));
        (void)WriteRuckigSegmentDiagnosticsCsv(seg_path, worst_success.time_result);
        (void)WriteKnotDiagnosticsCsv(knot_path, worst_success.time_result);
        (void)WriteSegmentShapeDiagnosticsCsv(arm, shape_path, worst_success.time_result);
        std::cout << "[SimDiag][MoveL_Global_Audit][WORST_CAPTURE] sample_idx=" << worst_success.sample_idx
                  << " severity=" << worst_success.severity
                  << " trace_csv=" << sample_path
                  << " segments_csv=" << seg_path
                  << " knots_csv=" << knot_path
                  << " shape_csv=" << shape_path << "\n";
    }
    if (best_success.valid) {
        const std::string sample_path = DeriveAuditDetailPath(cfg.csv_path, "__MoveL_Global_Audit_best_trace");
        const std::string seg_path = DeriveAuditDetailPath(cfg.csv_path, "__MoveL_Global_Audit_best_segments");
        const std::string knot_path = DeriveAuditDetailPath(cfg.csv_path, "__MoveL_Global_Audit_best_knots");
        const std::string shape_path = DeriveAuditDetailPath(cfg.csv_path, "__MoveL_Global_Audit_best_segment_shape");
        (void)WriteTimeResultSamplesCsv(arm, sample_path, best_success.time_result, std::max(0.002, cfg.dt * 0.5));
        (void)WriteRuckigSegmentDiagnosticsCsv(seg_path, best_success.time_result);
        (void)WriteKnotDiagnosticsCsv(knot_path, best_success.time_result);
        (void)WriteSegmentShapeDiagnosticsCsv(arm, shape_path, best_success.time_result);
        std::cout << "[SimDiag][MoveL_Global_Audit][BEST_CAPTURE] sample_idx=" << best_success.sample_idx
                  << " severity=" << best_success.severity
                  << " trace_csv=" << sample_path
                  << " segments_csv=" << seg_path
                  << " knots_csv=" << knot_path
                  << " shape_csv=" << shape_path << "\n";
    }

    RobotArm::PlanReport rep;
    rep.ok = (counters.fail == 0) && !timed_out;
    rep.reason = rep.ok ? "ok" : (timed_out ? "movel_global_audit_timeout" : "movel_global_audit_failed");
    rep.time_backend = arm.Get_Time_Parameterization_Backend_Name();
    AppendCsvRow(cfg.csv_path, cs.name, "MoveL_Global_Audit", rep, &agg_smoothness, &counters);

    RobotArm::PlanReport rep_td;
    rep_td.ok = (td_state.counters.total > 0) && (td_state.counters.fail == 0);
    rep_td.reason = (td_state.counters.total == 0)
                        ? "no_samples"
                        : (rep_td.ok ? "ok" : "movel_global_audit_translation_failed");
    rep_td.time_backend = arm.Get_Time_Parameterization_Backend_Name();
    AppendCsvRow(cfg.csv_path, cs.name, td_state.summary.test_name, rep_td, &td_smoothness, &td_state.counters);

    RobotArm::PlanReport rep_od;
    rep_od.ok = (od_state.counters.total > 0) && (od_state.counters.fail == 0);
    rep_od.reason = (od_state.counters.total == 0)
                        ? "no_samples"
                        : (rep_od.ok ? "ok" : "movel_global_audit_orientation_short_failed");
    rep_od.time_backend = arm.Get_Time_Parameterization_Backend_Name();
    AppendCsvRow(cfg.csv_path, cs.name, od_state.summary.test_name, rep_od, &od_smoothness, &od_state.counters);

    return rep.ok;
}

static bool BuildRandomDirectionScenario(RobotArm& arm,
                                         std::mt19937& rng,
                                         const Eigen::VectorXd& qlo,
                                         const Eigen::VectorXd& qhi,
                                         double distance_m,
                                         int max_attempts,
                                         const Eigen::VectorXd* fixed_q0_hw,
                                         double max_motion_ang_rad,
                                         Eigen::VectorXd* q_start_hw_out,
                                         Eigen::VectorXd* q_goal_hw_out,
                                         Eigen::VectorXd* pose_target_out,
                                         double* motion_ang_out) {
    if (q_start_hw_out == nullptr || q_goal_hw_out == nullptr || pose_target_out == nullptr) {
        return false;
    }

    const double tol_m = std::max(0.02, 0.08 * distance_m);
    const bool cap_motion_ang = (max_motion_ang_rad > 0.0) && std::isfinite(max_motion_ang_rad);
    for (int attempt = 0; attempt < max_attempts; ++attempt) {
        const Eigen::VectorXd q0 = (fixed_q0_hw && fixed_q0_hw->size() == 6)
            ? *fixed_q0_hw
            : SampleUniform6(rng, qlo, qhi);
        const Eigen::VectorXd q_far = SampleUniform6(rng, qlo, qhi);
        const Eigen::VectorXd pose0 = arm.Where_Is_Tool(q0);
        const Eigen::VectorXd pose_far = arm.Where_Is_Tool(q_far);
        if (pose0.size() != 6 || !pose0.allFinite()) {
            continue;
        }
        if (pose_far.size() != 6 || !pose_far.allFinite()) {
            continue;
        }

        const Eigen::Vector3d p0 = pose0.head<3>();
        const Eigen::Vector3d p_far = pose_far.head<3>();
        if ((p_far - p0).norm() + tol_m < distance_m) {
            continue;
        }

        bool found = false;
        double best_err = std::numeric_limits<double>::infinity();
        double best_ang = 0.0;
        Eigen::VectorXd best_q;
        Eigen::VectorXd best_pose;
        const Eigen::Matrix3d R0 = RpyXYZToR(pose0.tail<3>());
        for (int step = 1; step <= 24; ++step) {
            const double alpha = static_cast<double>(step) / 24.0;
            const Eigen::VectorXd q1 = q0 + alpha * (q_far - q0);
            const Eigen::VectorXd pose1 = arm.Where_Is_Tool(q1);
            if (pose1.size() != 6 || !pose1.allFinite()) {
                continue;
            }
            const Eigen::Matrix3d R1 = RpyXYZToR(pose1.tail<3>());
            const double motion_ang = pinocchio::log3(R0.transpose() * R1).norm();
            if (cap_motion_ang && motion_ang > max_motion_ang_rad) {
                continue;
            }
            const double pos_dist = (pose1.head<3>() - p0).norm();
            const double err = std::abs(pos_dist - distance_m);
            if (err < best_err) {
                best_err = err;
                best_ang = motion_ang;
                best_q = q1;
                best_pose = pose1;
            }
            if (err <= tol_m) {
                found = true;
                best_ang = motion_ang;
                best_q = q1;
                best_pose = pose1;
                break;
            }
        }
        if (!found && !(best_err <= tol_m)) {
            continue;
        }

        *q_start_hw_out = q0;
        *q_goal_hw_out = best_q;
        *pose_target_out = best_pose;
        if (motion_ang_out) *motion_ang_out = best_ang;
        return true;
    }
    return false;
}

struct RandDirV1Config {
    bool enabled{false};
    bool log{false};
    int movel_candidates{1};
    bool movel_use_slowdown{false};
    int movel_slowdown_passes{0};
    double movel_slowdown_v_scale{0.80};
    double movel_slowdown_a_scale{0.70};
    double movel_slowdown_j_scale{0.60};
    double guard_min_sigma{0.0};
    double guard_max_abs_dq{0.0};
    double guard_max_abs_ddq{0.0};
    double guard_max_abs_jerk_proxy{0.0};
    double guard_max_severity{0.0};
    Eigen::VectorXd base_vmax_hw{Eigen::VectorXd::Zero(6)};
    Eigen::VectorXd base_amax_hw{Eigen::VectorXd::Zero(6)};
    Eigen::VectorXd base_jmax_hw{Eigen::VectorXd::Zero(6)};
};

struct RandDirMotionTrial {
    bool valid{false};
    bool ok{false};
    bool has_sm{false};
    int candidate_idx{-1};
    int slowdown_pass{0};
    double v_scale{1.0};
    double a_scale{1.0};
    double j_scale{1.0};
    double severity{std::numeric_limits<double>::infinity()};
    Eigen::VectorXd q_ref_hw{};
    RobotArm::PlanReport rep{};
    SmoothnessMetrics sm{};
    robot::TimeParameterizationResult time_result{};
};

static Eigen::VectorXd ClampPositiveLimits(const Eigen::VectorXd& in, double fallback) {
    Eigen::VectorXd out = in;
    if (out.size() != 6) {
        out = Eigen::VectorXd::Constant(6, fallback);
        return out;
    }
    for (int i = 0; i < out.size(); ++i) {
        if (!std::isfinite(out[i]) || out[i] <= 0.0) {
            out[i] = fallback;
        }
    }
    return out;
}

static void ApplyScaledJointLimits(RobotArm& arm,
                                   const Eigen::VectorXd& base_vmax_hw,
                                   const Eigen::VectorXd& base_amax_hw,
                                   const Eigen::VectorXd& base_jmax_hw,
                                   double v_scale,
                                   double a_scale,
                                   double j_scale) {
    const double v_s = std::max(0.05, std::min(1.0, v_scale));
    const double a_s = std::max(0.05, std::min(1.0, a_scale));
    const double j_s = std::max(0.02, std::min(1.0, j_scale));
    arm.Set_Joint_Speed_Limit((base_vmax_hw.array() * v_s).matrix());
    arm.Set_Joint_Accel_Limit((base_amax_hw.array() * a_s).matrix());
    arm.Set_Joint_Jerk_Limit((base_jmax_hw.array() * j_s).matrix());
}

static RandDirV1Config BuildRandDirV1Config() {
    RandDirV1Config out;
    // Land V3-ultra as the default policy for random-direction benchmark.
    // Can still be disabled explicitly via SIMDIAG_RANDDIR_V1_ENABLE=0.
    out.enabled = getenv_bool("SIMDIAG_RANDDIR_V1_ENABLE", true);
    out.log = getenv_bool("SIMDIAG_RANDDIR_V1_LOG", false);
    out.movel_candidates =
        std::max(1, getenv_int("SIMDIAG_RANDDIR_V1_MOVEL_CANDIDATES", out.enabled ? 1 : 1));
    out.movel_use_slowdown =
        getenv_bool("SIMDIAG_RANDDIR_V1_SLOWDOWN_ENABLE", out.enabled);
    out.movel_slowdown_passes =
        std::max(0, getenv_int("SIMDIAG_RANDDIR_V1_SLOWDOWN_PASSES",
                               (out.enabled && out.movel_use_slowdown) ? 4 : 0));
    out.movel_slowdown_v_scale =
        getenv_double("SIMDIAG_RANDDIR_V1_SLOWDOWN_V_SCALE", 0.78);
    out.movel_slowdown_a_scale =
        getenv_double("SIMDIAG_RANDDIR_V1_SLOWDOWN_A_SCALE", 0.65);
    out.movel_slowdown_j_scale =
        getenv_double("SIMDIAG_RANDDIR_V1_SLOWDOWN_J_SCALE", 0.50);
    out.guard_min_sigma =
        getenv_double("SIMDIAG_RANDDIR_V1_GUARD_MIN_SIGMA", 0.0);
    out.guard_max_abs_dq =
        getenv_double("SIMDIAG_RANDDIR_V1_GUARD_MAX_ABS_DQ", out.enabled ? 1.00 : 0.0);
    out.guard_max_abs_ddq =
        getenv_double("SIMDIAG_RANDDIR_V1_GUARD_MAX_ABS_DDQ", out.enabled ? 3.00 : 0.0);
    out.guard_max_abs_jerk_proxy =
        getenv_double("SIMDIAG_RANDDIR_V1_GUARD_MAX_ABS_JERK", out.enabled ? 10.0 : 0.0);
    out.guard_max_severity =
        getenv_double("SIMDIAG_RANDDIR_V1_GUARD_MAX_SEVERITY", out.enabled ? 21.0 : 0.0);

    const robot::RobotControlSystemConfig defaults =
        robot::MakeDefaultRobotControlSystemConfig("");
    out.base_vmax_hw = ClampPositiveLimits(defaults.joint_limits.v_max, 1.0);
    out.base_amax_hw = ClampPositiveLimits(defaults.joint_limits.a_max, 5.0);
    out.base_jmax_hw = ClampPositiveLimits(defaults.joint_limits.j_max, 10.0);

    Eigen::VectorXd env_v(6), env_a(6), env_j(6);
    if (parse_vec6_env("SIMDIAG_RANDDIR_V1_BASE_VMAX_HW", env_v)) {
        out.base_vmax_hw = ClampPositiveLimits(env_v, 1.0);
    }
    if (parse_vec6_env("SIMDIAG_RANDDIR_V1_BASE_AMAX_HW", env_a)) {
        out.base_amax_hw = ClampPositiveLimits(env_a, 5.0);
    }
    if (parse_vec6_env("SIMDIAG_RANDDIR_V1_BASE_JMAX_HW", env_j)) {
        out.base_jmax_hw = ClampPositiveLimits(env_j, 10.0);
    }
    return out;
}

static bool RandDirTrialPassesRiskGate(const RandDirV1Config& cfg, const RandDirMotionTrial& trial) {
    if (!trial.valid || !trial.ok || !trial.has_sm) {
        return false;
    }
    if (cfg.guard_min_sigma > 0.0 && std::isfinite(trial.rep.min_sigma) &&
        trial.rep.min_sigma < cfg.guard_min_sigma) {
        return false;
    }
    if (cfg.guard_max_abs_dq > 0.0 && trial.sm.max_abs_dq > cfg.guard_max_abs_dq) {
        return false;
    }
    if (cfg.guard_max_abs_ddq > 0.0 && trial.sm.max_abs_ddq > cfg.guard_max_abs_ddq) {
        return false;
    }
    if (cfg.guard_max_abs_jerk_proxy > 0.0 &&
        trial.sm.max_abs_jerk_proxy > cfg.guard_max_abs_jerk_proxy) {
        return false;
    }
    if (cfg.guard_max_severity > 0.0 && trial.severity > cfg.guard_max_severity) {
        return false;
    }
    return true;
}

static bool IsBetterRandDirTrial(const RandDirV1Config& cfg,
                                 bool use_gate,
                                 const RandDirMotionTrial& lhs,
                                 const RandDirMotionTrial& rhs) {
    if (!lhs.valid) return false;
    if (!rhs.valid) return true;

    const bool lhs_gate = use_gate && RandDirTrialPassesRiskGate(cfg, lhs);
    const bool rhs_gate = use_gate && RandDirTrialPassesRiskGate(cfg, rhs);
    if (lhs_gate != rhs_gate) return lhs_gate;
    if (lhs.ok != rhs.ok) return lhs.ok;
    if (lhs.has_sm != rhs.has_sm) return lhs.has_sm;
    if (lhs.has_sm && rhs.has_sm && std::abs(lhs.severity - rhs.severity) > 1e-12) {
        return lhs.severity < rhs.severity;
    }
    const bool lhs_t_ok = std::isfinite(lhs.rep.T_total) && lhs.rep.T_total > 0.0;
    const bool rhs_t_ok = std::isfinite(rhs.rep.T_total) && rhs.rep.T_total > 0.0;
    if (lhs_t_ok != rhs_t_ok) return lhs_t_ok;
    if (lhs_t_ok && rhs_t_ok && std::abs(lhs.rep.T_total - rhs.rep.T_total) > 1e-12) {
        return lhs.rep.T_total < rhs.rep.T_total;
    }
    return lhs.candidate_idx < rhs.candidate_idx;
}

static Eigen::VectorXd BuildMoveLRefCandidate(std::mt19937& rng,
                                              int candidate_idx,
                                              const Eigen::VectorXd& q0,
                                              const Eigen::VectorXd& q_goal,
                                              const Eigen::VectorXd& qlo,
                                              const Eigen::VectorXd& qhi) {
    if (candidate_idx <= 0) return q_goal;
    if (candidate_idx == 1) return q0;
    if (candidate_idx == 2) return 0.5 * (q0 + q_goal);

    std::uniform_real_distribution<double> alpha_unif(0.0, 1.0);
    std::normal_distribution<double> gauss01(0.0, 1.0);
    const double alpha = alpha_unif(rng);
    Eigen::VectorXd q_ref = (1.0 - alpha) * q0 + alpha * q_goal;
    for (int i = 0; i < q_ref.size(); ++i) {
        const double delta = q_goal[i] - q0[i];
        const double sigma = std::max(0.02, 0.10 * std::abs(delta));
        const double perturb = std::max(-0.25, std::min(0.25, sigma * gauss01(rng)));
        q_ref[i] = std::min(std::max(q_ref[i] + perturb, qlo[i]), qhi[i]);
    }
    return q_ref;
}

static bool RunRandomDirectionDistanceBenchmark(RobotArm& arm, const Config& cfg, const Case& cs) {
    const bool enabled = getenv_bool("SIMDIAG_RANDDIR_DISTANCE_BENCHMARK", false);
    if (!enabled) return true;
    const bool motion_log = getenv_bool("SIMDIAG_RANDDIR_MOTION_LOG", false);
    const bool force_start_q0 = getenv_bool("SIMDIAG_RANDDIR_FORCE_START_Q0", false);
    const double randdir_max_ang_rad = getenv_double("SIMDIAG_RANDDIR_MAX_ANG_RAD", 0.0);

    const int samples = std::max(1, getenv_int("SIMDIAG_RANDDIR_SAMPLES", 100));
    const int max_attempts = std::max(50, getenv_int("SIMDIAG_RANDDIR_MAX_ATTEMPTS", 4000));
    const int progress_every = std::max(1, getenv_int("SIMDIAG_RANDDIR_PROGRESS_EVERY", 20));
    const std::vector<double> distances_m{
        getenv_double("SIMDIAG_RANDDIR_DIST_1_M", 0.10),
        getenv_double("SIMDIAG_RANDDIR_DIST_2_M", 1.00),
        getenv_double("SIMDIAG_RANDDIR_DIST_3_M", 2.00),
    };
    const std::string summary_csv = DeriveAuditDetailPath(cfg.csv_path, "__randdir_summary");

    Eigen::VectorXd qlo = cs.q_start_hw, qhi = cs.q_start_hw;
    if (cfg.qmin_hw.size() == 6 && cfg.qmax_hw.size() == 6) {
        qlo = cfg.qmin_hw;
        qhi = cfg.qmax_hw;
    } else {
        qlo = cs.q_start_hw.array() - 1.0;
        qhi = cs.q_start_hw.array() + 1.0;
    }

    std::mt19937 rng(20260315);
    const std::vector<std::string> motion_types{"PTP", "MoveJ", "MoveL"};
    const RandDirV1Config randdir_v1 = BuildRandDirV1Config();

    std::cout << "[SimDiag][RandDirBenchmark] enabled samples=" << samples
              << " max_attempts=" << max_attempts
              << " force_start_q0=" << (force_start_q0 ? 1 : 0)
              << " max_ang_rad=" << randdir_max_ang_rad
              << " v1_enable=" << (randdir_v1.enabled ? 1 : 0)
              << " v1_movel_candidates=" << randdir_v1.movel_candidates
              << " v1_slowdown=" << ((randdir_v1.enabled && randdir_v1.movel_use_slowdown) ? 1 : 0)
              << "\n" << std::flush;

    for (double distance_m : distances_m) {
        if (!(distance_m > 0.0)) {
            continue;
        }
        const std::string distance_label = FormatDistanceLabel(distance_m);
        std::map<std::string, AuditSummary> summaries;
        std::map<std::string, AuditCounters> counters_map;
        std::map<std::string, SmoothnessAccumulator> smoothness_map;
        std::map<std::string, std::vector<double>> total_time_map;
        std::map<std::string, std::map<std::string, int>> failure_reasons;
        std::map<std::string, AuditDetailedCapture> worst_map;
        std::map<std::string, AuditDetailedCapture> best_map;
        int v1_movel_gate_pass = 0;
        int v1_movel_gate_fallback = 0;
        int v1_movel_slowdown_used = 0;
        for (const std::string& motion_type : motion_types) {
            summaries[motion_type].test_name = motion_type + "_RandDir_" + distance_label;
        }

        std::cout << "[SimDiag][RandDirBenchmark] distance=" << distance_label
                  << " samples=" << samples << "\n" << std::flush;
        for (int k = 0; k < samples; ++k) {
            if (k == 0 || ((k + 1) % progress_every) == 0 || (k + 1) == samples) {
                std::cout << "[SimDiag][RandDirBenchmark][PROGRESS] distance=" << distance_label
                          << " sample=" << k << "/" << samples
                          << " ptp_pass=" << counters_map["PTP"].pass
                          << " movej_pass=" << counters_map["MoveJ"].pass
                          << " movel_pass=" << counters_map["MoveL"].pass
                          << " movel_fail=" << counters_map["MoveL"].fail
                          << "\n" << std::flush;
            }
            Eigen::VectorXd q0, q_goal, pose_target;
            double motion_ang = 0.0;
            if (!BuildRandomDirectionScenario(arm, rng, qlo, qhi, distance_m, max_attempts,
                                              force_start_q0 ? &cs.q_start_hw : nullptr,
                                              randdir_max_ang_rad,
                                              &q0, &q_goal, &pose_target, &motion_ang)) {
                for (const std::string& motion_type : motion_types) {
                    counters_map[motion_type].attempted++;
                    counters_map[motion_type].skipped++;
                    RecordAuditSample(&summaries[motion_type], "screening_skipped", k, false,
                                      "failed_to_construct_reachable_random_direction_pair",
                                      distance_m, 0.0, q0, q_goal, pose_target, RobotArm::PlanReport{}, nullptr);
                }
                continue;
            }

            for (const std::string& motion_type : motion_types) {
                const auto t_motion_begin = std::chrono::steady_clock::now();
                if (motion_log) {
                    std::cout << "[SimDiag][RandDirBenchmark] distance=" << distance_label
                              << " sample=" << k
                              << " motion=" << motion_type
                              << " begin\n" << std::flush;
                }
                counters_map[motion_type].attempted++;
                const bool use_v1_movel = randdir_v1.enabled && (motion_type == "MoveL");
                const bool use_gate = use_v1_movel;
                const int candidate_count = use_v1_movel ? randdir_v1.movel_candidates : 1;
                const int slowdown_passes =
                    (use_v1_movel && randdir_v1.movel_use_slowdown) ? randdir_v1.movel_slowdown_passes : 0;
                RandDirMotionTrial best_trial;

                for (int candidate_idx = 0; candidate_idx < candidate_count; ++candidate_idx) {
                    const Eigen::VectorXd q_ref = use_v1_movel
                        ? BuildMoveLRefCandidate(rng, candidate_idx, q0, q_goal, qlo, qhi)
                        : q_goal;
                    RandDirMotionTrial best_for_candidate;

                    for (int slow_pass = 0; slow_pass <= slowdown_passes; ++slow_pass) {
                        double v_scale = 1.0;
                        double a_scale = 1.0;
                        double j_scale = 1.0;
                        if (use_v1_movel && slow_pass > 0) {
                            v_scale = std::pow(randdir_v1.movel_slowdown_v_scale, static_cast<double>(slow_pass));
                            a_scale = std::pow(randdir_v1.movel_slowdown_a_scale, static_cast<double>(slow_pass));
                            j_scale = std::pow(randdir_v1.movel_slowdown_j_scale, static_cast<double>(slow_pass));
                        }
                        if (use_v1_movel) {
                            ApplyScaledJointLimits(arm,
                                                   randdir_v1.base_vmax_hw,
                                                   randdir_v1.base_amax_hw,
                                                   randdir_v1.base_jmax_hw,
                                                   v_scale,
                                                   a_scale,
                                                   j_scale);
                        }

                        RandDirMotionTrial trial;
                        trial.valid = true;
                        trial.candidate_idx = candidate_idx;
                        trial.slowdown_pass = slow_pass;
                        trial.v_scale = v_scale;
                        trial.a_scale = a_scale;
                        trial.j_scale = j_scale;
                        trial.q_ref_hw = q_ref;

                        if (motion_type == "PTP") {
                            trial.ok = arm.SelfTest_MoveJ(q0, q_goal, nullptr, &trial.rep, &trial.time_result);
                        } else if (motion_type == "MoveJ") {
                            const Eigen::VectorXd qmid = SampleMoveJMidpoint(rng, q0, q_goal, qlo, qhi);
                            Eigen::MatrixXd seq(6, 3);
                            seq.col(0) = q0;
                            seq.col(1) = qmid;
                            seq.col(2) = q_goal;
                            trial.ok = arm.SelfTest_MoveJSequence(seq, nullptr, &trial.rep, &trial.time_result);
                        } else if (use_v1_movel) {
                            trial.ok = arm.SelfTest_MoveL(q0, q_ref, pose_target, nullptr, &trial.rep, &trial.time_result);
                        } else {
                            trial.ok = arm.SelfTest_MoveL(q0, q_goal, pose_target, nullptr, &trial.rep, &trial.time_result);
                        }

                        if (trial.ok) {
                            SmoothnessMetrics sm;
                            std::string smooth_error;
                            if (ComputeSmoothnessMetrics(arm,
                                                         trial.time_result,
                                                         std::max(0.002, cfg.dt * 0.5),
                                                         &sm,
                                                         &smooth_error)) {
                                trial.has_sm = true;
                                trial.sm = sm;
                                trial.severity = ComputeAuditSeverity(true, trial.rep, &trial.sm, distance_m, motion_ang);
                            } else {
                                trial.severity = 5e5;
                            }
                        } else {
                            trial.severity = ComputeAuditSeverity(false, trial.rep, nullptr, distance_m, motion_ang);
                        }

                        if (IsBetterRandDirTrial(randdir_v1, use_gate, trial, best_for_candidate)) {
                            best_for_candidate = trial;
                        }
                        if (use_v1_movel && RandDirTrialPassesRiskGate(randdir_v1, trial)) {
                            break;
                        }
                    }

                    if (IsBetterRandDirTrial(randdir_v1, use_gate, best_for_candidate, best_trial)) {
                        best_trial = best_for_candidate;
                    }
                }

                if (use_v1_movel) {
                    ApplyScaledJointLimits(arm,
                                           randdir_v1.base_vmax_hw,
                                           randdir_v1.base_amax_hw,
                                           randdir_v1.base_jmax_hw,
                                           1.0,
                                           1.0,
                                           1.0);
                }

                counters_map[motion_type].total++;
                if (!best_trial.valid || !best_trial.ok) {
                    RobotArm::PlanReport rep = best_trial.rep;
                    if (!best_trial.valid) {
                        rep.ok = false;
                        rep.reason = "no_valid_candidate";
                        rep.time_backend = arm.Get_Time_Parameterization_Backend_Name();
                    }
                    if (rep.reason.empty()) {
                        rep.reason = "planning_failed";
                    }
                    if (motion_log) {
                        const double motion_ms =
                            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_motion_begin).count();
                        std::cout << "[SimDiag][RandDirBenchmark] distance=" << distance_label
                                  << " sample=" << k
                                  << " motion=" << motion_type
                                  << " ok=0 elapsed_ms=" << motion_ms
                                  << " reason=" << rep.reason << "\n" << std::flush;
                    }
                    counters_map[motion_type].fail++;
                    failure_reasons[motion_type][rep.reason]++;
                    RecordAuditSample(&summaries[motion_type], MakeAuditBucketName(rep, distance_m), k, false,
                                      rep.reason, distance_m, motion_ang, q0, q_goal, pose_target, rep, nullptr);
                    continue;
                }

                if (motion_log) {
                    const double motion_ms =
                        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_motion_begin).count();
                    std::cout << "[SimDiag][RandDirBenchmark] distance=" << distance_label
                              << " sample=" << k
                              << " motion=" << motion_type
                              << " ok=1 elapsed_ms=" << motion_ms
                              << " T_total=" << best_trial.time_result.trajectory.total_time_s
                              << " candidate_idx=" << best_trial.candidate_idx
                              << " slowdown_pass=" << best_trial.slowdown_pass
                              << " selected_vaj_scale=" << best_trial.v_scale << "/" << best_trial.a_scale << "/" << best_trial.j_scale
                              << "\n" << std::flush;
                }

                if (use_v1_movel) {
                    if (best_trial.slowdown_pass > 0) {
                        ++v1_movel_slowdown_used;
                    }
                    if (RandDirTrialPassesRiskGate(randdir_v1, best_trial)) {
                        ++v1_movel_gate_pass;
                    } else {
                        ++v1_movel_gate_fallback;
                    }
                    if (randdir_v1.log) {
                        std::cout << "[SimDiag][RandDirBenchmark][V1_SELECT] distance=" << distance_label
                                  << " sample=" << k
                                  << " motion=" << motion_type
                                  << " candidate_idx=" << best_trial.candidate_idx
                                  << " slowdown_pass=" << best_trial.slowdown_pass
                                  << " gate=" << (RandDirTrialPassesRiskGate(randdir_v1, best_trial) ? 1 : 0)
                                  << " severity=" << best_trial.severity
                                  << " min_sigma=" << best_trial.rep.min_sigma
                                  << " max_abs_dq=" << best_trial.sm.max_abs_dq
                                  << " max_abs_ddq=" << best_trial.sm.max_abs_ddq
                                  << " max_abs_jerk_proxy=" << best_trial.sm.max_abs_jerk_proxy
                                  << "\n";
                    }
                }

                counters_map[motion_type].pass++;
                total_time_map[motion_type].push_back(best_trial.time_result.trajectory.total_time_s);
                if (best_trial.has_sm) {
                    smoothness_map[motion_type].Add(best_trial.sm);
                    RecordAuditSample(&summaries[motion_type], MakeAuditBucketName(best_trial.rep, distance_m), k, true,
                                      best_trial.rep.reason, distance_m, motion_ang, q0, q_goal, pose_target, best_trial.rep, &best_trial.sm);
                    const double severity = best_trial.severity;
                    AuditDetailedCapture& worst = worst_map[motion_type];
                    if (!worst.valid || severity > worst.severity) {
                        worst.valid = true;
                        worst.sample_idx = k;
                        worst.severity = severity;
                        worst.motion_span = distance_m;
                        worst.motion_ang = motion_ang;
                        worst.q_start_hw = q0;
                        worst.pose_target = pose_target;
                        worst.rep = best_trial.rep;
                        worst.sm = best_trial.sm;
                        worst.time_result = best_trial.time_result;
                    }
                    AuditDetailedCapture& best = best_map[motion_type];
                    if (!best.valid || severity < best.severity) {
                        best.valid = true;
                        best.sample_idx = k;
                        best.severity = severity;
                        best.motion_span = distance_m;
                        best.motion_ang = motion_ang;
                        best.q_start_hw = q0;
                        best.pose_target = pose_target;
                        best.rep = best_trial.rep;
                        best.sm = best_trial.sm;
                        best.time_result = best_trial.time_result;
                    }
                } else {
                    RecordAuditSample(&summaries[motion_type], MakeAuditBucketName(best_trial.rep, distance_m), k, true,
                                      best_trial.rep.reason, distance_m, motion_ang, q0, q_goal, pose_target, best_trial.rep, nullptr);
                }
            }
        }

        for (const std::string& motion_type : motion_types) {
            const std::string test_name = motion_type + "_RandDir_" + distance_label;
            summaries[motion_type].test_name = test_name;
            const SmoothnessMetrics agg = smoothness_map[motion_type].Finalize();
            const std::vector<double>& total_times = total_time_map[motion_type];

            RobotArm::PlanReport rep;
            rep.ok = (counters_map[motion_type].fail == 0);
            rep.reason = rep.ok ? "ok" : "randdir_benchmark_failed";
            rep.time_backend = arm.Get_Time_Parameterization_Backend_Name();
            AppendCsvRow(cfg.csv_path, cs.name, test_name, rep, &agg, &counters_map[motion_type]);

            RandomDirectionBenchmarkSummary summary_row;
            summary_row.motion_type = motion_type;
            summary_row.distance_label = distance_label;
            summary_row.distance_m = distance_m;
            summary_row.counters = counters_map[motion_type];
            summary_row.smoothness = agg;
            if (!total_times.empty()) {
                double sum = 0.0;
                for (double v : total_times) sum += v;
                summary_row.mean_total_time_s = sum / static_cast<double>(total_times.size());
                summary_row.p95_total_time_s = ComputePercentile(total_time_map[motion_type], 95.0);
                summary_row.p99_total_time_s = ComputePercentile(total_time_map[motion_type], 99.0);
            }
            AppendRandomDirectionBenchmarkSummaryRow(summary_csv, summary_row);

            std::cout << "[SimDiag][" << test_name << "] attempted=" << counters_map[motion_type].attempted
                      << " total=" << counters_map[motion_type].total
                      << " pass=" << counters_map[motion_type].pass
                      << " fail=" << counters_map[motion_type].fail
                      << " skipped=" << counters_map[motion_type].skipped
                      << " mean_T=" << summary_row.mean_total_time_s
                      << " p95_T=" << summary_row.p95_total_time_s
                      << " p99_ddq=" << agg.max_abs_ddq_p99
                      << " p99_jerk=" << agg.max_abs_jerk_proxy_p99
                      << " p99_peak=" << agg.ddq_peak_density_p99
                      << " p99_flip=" << agg.jerk_sign_flip_density_p99 << "\n";
            PrintAuditBucketSummary(summaries[motion_type]);
            WriteAuditBucketCsv(DeriveAuditDetailPath(cfg.csv_path, "__" + test_name + "_buckets"), summaries[motion_type]);
            WriteAuditWorstSamplesCsv(DeriveAuditDetailPath(cfg.csv_path, "__" + test_name + "_worst"), summaries[motion_type]);
            if (worst_map[motion_type].valid) {
                const std::string trace_path = DeriveAuditDetailPath(cfg.csv_path, "__" + test_name + "_worst_trace");
                const std::string knot_path = DeriveAuditDetailPath(cfg.csv_path, "__" + test_name + "_worst_knots");
                const std::string shape_path = DeriveAuditDetailPath(cfg.csv_path, "__" + test_name + "_worst_segment_shape");
                (void)WriteTimeResultSamplesCsv(arm, trace_path, worst_map[motion_type].time_result, std::max(0.002, cfg.dt * 0.5));
                (void)WriteKnotDiagnosticsCsv(knot_path, worst_map[motion_type].time_result);
                (void)WriteSegmentShapeDiagnosticsCsv(arm, shape_path, worst_map[motion_type].time_result);
                std::cout << "[SimDiag][" << test_name << "][WORST_CAPTURE] sample_idx="
                          << worst_map[motion_type].sample_idx
                          << " severity=" << worst_map[motion_type].severity
                          << " trace_csv=" << trace_path
                          << " knots_csv=" << knot_path
                          << " shape_csv=" << shape_path << "\n";
            }
            if (best_map[motion_type].valid) {
                const std::string trace_path = DeriveAuditDetailPath(cfg.csv_path, "__" + test_name + "_best_trace");
                const std::string knot_path = DeriveAuditDetailPath(cfg.csv_path, "__" + test_name + "_best_knots");
                const std::string shape_path = DeriveAuditDetailPath(cfg.csv_path, "__" + test_name + "_best_segment_shape");
                (void)WriteTimeResultSamplesCsv(arm, trace_path, best_map[motion_type].time_result, std::max(0.002, cfg.dt * 0.5));
                (void)WriteKnotDiagnosticsCsv(knot_path, best_map[motion_type].time_result);
                (void)WriteSegmentShapeDiagnosticsCsv(arm, shape_path, best_map[motion_type].time_result);
                std::cout << "[SimDiag][" << test_name << "][BEST_CAPTURE] sample_idx="
                          << best_map[motion_type].sample_idx
                          << " severity=" << best_map[motion_type].severity
                          << " trace_csv=" << trace_path
                          << " knots_csv=" << knot_path
                          << " shape_csv=" << shape_path << "\n";
            }
        }
        if (randdir_v1.enabled) {
            std::cout << "[SimDiag][RandDirBenchmark][V1_SUMMARY] distance=" << distance_label
                      << " movel_gate_pass=" << v1_movel_gate_pass
                      << " movel_gate_fallback=" << v1_movel_gate_fallback
                      << " movel_slowdown_used=" << v1_movel_slowdown_used
                      << "\n";
        }
    }

    return true;
}

static bool RunMoveLWorkspaceSweep(RobotArm& arm, const Config& cfg_in, const Case& cs) {
    const bool enabled = cfg_in.movel_workspace_sweep || getenv_bool("SIMDIAG_MOVEL_SWEEP", false);
    if (!enabled) return true;

    Config cfg = cfg_in;
    cfg.movel_sweep_samples = std::max(1, getenv_int("SIMDIAG_MOVEL_SWEEP_SAMPLES", cfg.movel_sweep_samples));
    cfg.movel_sweep_dirs = std::max(1, getenv_int("SIMDIAG_MOVEL_SWEEP_DIRS", cfg.movel_sweep_dirs));
    cfg.movel_sweep_step_small_m = getenv_double("SIMDIAG_MOVEL_SWEEP_STEP_SMALL", cfg.movel_sweep_step_small_m);
    cfg.movel_sweep_step_large_m = getenv_double("SIMDIAG_MOVEL_SWEEP_STEP_LARGE", cfg.movel_sweep_step_large_m);
    cfg.movel_sweep_max_fails_to_print = std::max(1, getenv_int("SIMDIAG_MOVEL_SWEEP_PRINT_FAILS", cfg.movel_sweep_max_fails_to_print));
    const double screen_step = std::max(0.005, std::min(cfg.movel_sweep_step_small_m, getenv_double("SIMDIAG_MOVEL_SWEEP_SCREEN_STEP", 0.01)));

    Eigen::VectorXd qlo = cs.q_start_hw, qhi = cs.q_start_hw;
    if (cfg.qmin_hw.size() == 6 && cfg.qmax_hw.size() == 6) {
        qlo = cfg.qmin_hw;
        qhi = cfg.qmax_hw;
    } else {
        qlo = cs.q_start_hw.array() - 0.8;
        qhi = cs.q_start_hw.array() + 0.8;
    }

    std::cout << "[SimDiag][MoveL_Sweep] samples=" << cfg.movel_sweep_samples
              << " dirs=" << cfg.movel_sweep_dirs
              << " step_small=" << cfg.movel_sweep_step_small_m
              << " step_large=" << cfg.movel_sweep_step_large_m
              << "\n" << std::flush;

    std::vector<Eigen::Vector3d> dirs;
    dirs.reserve(6);
    dirs.push_back(Eigen::Vector3d( 1, 0, 0));
    dirs.push_back(Eigen::Vector3d(-1, 0, 0));
    dirs.push_back(Eigen::Vector3d( 0, 1, 0));
    dirs.push_back(Eigen::Vector3d( 0,-1, 0));
    dirs.push_back(Eigen::Vector3d( 0, 0, 1));
    dirs.push_back(Eigen::Vector3d( 0, 0,-1));
    if (cfg.movel_sweep_dirs < (int)dirs.size()) dirs.resize((size_t)cfg.movel_sweep_dirs);

    std::mt19937 rng(20260226);

    int total = 0, pass = 0, fail = 0, printed = 0, skipped_samples = 0;

    // Progress reporting (sweep can be heavy; without progress prints it looks frozen)
    const int progress_every = std::max(1, getenv_int("SIMDIAG_MOVEL_SWEEP_PROGRESS_EVERY", 25));
    const int total_calls_est = cfg.movel_sweep_samples * (int)dirs.size() * 2;
    std::cout << "[SimDiag][MoveL_Sweep] estimated_calls=" << total_calls_est
              << " (set SIMDIAG_MOVEL_SWEEP_PROGRESS_EVERY to tune progress prints)\n" << std::flush;

    const auto t0 = std::chrono::steady_clock::now();
    auto print_progress = [&](int k_now) {
        const auto t1 = std::chrono::steady_clock::now();
        const double sec = std::chrono::duration<double>(t1 - t0).count();
        const double pct = (cfg.movel_sweep_samples > 0) ? (100.0 * (double)(k_now) / (double)cfg.movel_sweep_samples) : 0.0;
        const auto old_flags = std::cout.flags();
        const auto old_prec = std::cout.precision();
        std::cout << "[SimDiag][MoveL_Sweep][PROGRESS] k=" << k_now
                  << "/" << cfg.movel_sweep_samples
                  << " (" << std::fixed << std::setprecision(1) << pct << "%)"
                  << " total=" << total
                  << " pass=" << pass
                  << " fail=" << fail
                  << " elapsed_s=" << std::fixed << std::setprecision(1) << sec
                  << "\n" << std::flush;
        std::cout.flags(old_flags);
        std::cout.precision(old_prec);
    };

    // aggregate best/worst
    double max_vr = 0.0, max_ar = 0.0, max_jr = 0.0;
    double min_sigma = std::numeric_limits<double>::infinity();
    double min_margin = std::numeric_limits<double>::infinity();
    double max_line_dev = 0.0;
    double max_rot_err = 0.0;
    SmoothnessAccumulator smoothness_acc;

    auto update_agg = [&](const RobotArm::PlanReport& rep) {
        max_vr = std::max(max_vr, rep.max_v_ratio);
        max_ar = std::max(max_ar, rep.max_a_ratio);
        max_jr = std::max(max_jr, rep.max_j_ratio);
        if (std::isfinite(rep.min_sigma)) min_sigma = std::min(min_sigma, rep.min_sigma);
        if (std::isfinite(rep.min_q_margin)) min_margin = std::min(min_margin, rep.min_q_margin);
        max_line_dev = std::max(max_line_dev, rep.max_line_dev_m);
        max_rot_err = std::max(max_rot_err, rep.max_rot_err_rad);
    };

    for (int k = 0; k < cfg.movel_sweep_samples; ++k) {
        if (k == 0 || (k % progress_every) == 0) {
            print_progress(k);
        }
        Eigen::VectorXd q0 = SampleUniform6(rng, qlo, qhi);

        Eigen::VectorXd pose0 = arm.Where_Is_Tool(q0);
        if (pose0.size() != 6 || !pose0.allFinite()) {
            continue;
        }

        std::vector<bool> dir_viable(dirs.size(), false);
        for (std::size_t dir_idx = 0; dir_idx < dirs.size(); ++dir_idx) {
            Eigen::VectorXd pose_screen = pose0;
            pose_screen[0] += dirs[dir_idx].x() * screen_step;
            pose_screen[1] += dirs[dir_idx].y() * screen_step;
            pose_screen[2] += dirs[dir_idx].z() * screen_step;
            RobotArm::PlanReport screen_rep;
            if (arm.SelfTest_MoveL(q0, pose_screen, nullptr, &screen_rep)) {
                dir_viable[dir_idx] = true;
            }
        }
        const bool any_viable = std::any_of(dir_viable.begin(), dir_viable.end(), [](bool v) { return v; });
        if (!any_viable) {
            skipped_samples++;
            continue;
        }

        for (std::size_t dir_idx = 0; dir_idx < dirs.size(); ++dir_idx) {
            if (!dir_viable[dir_idx]) {
                continue;
            }
            const auto& d = dirs[dir_idx];
            for (int step_id = 0; step_id < 2; ++step_id) {
                const double step = (step_id == 0 ? cfg.movel_sweep_step_small_m : cfg.movel_sweep_step_large_m);

                Eigen::VectorXd pose_t = pose0;
                pose_t[0] += d.x() * step;
                pose_t[1] += d.y() * step;
                pose_t[2] += d.z() * step;

                Eigen::MatrixXd q_traj;
                RobotArm::PlanReport rep;
                robot::TimeParameterizationResult time_result;
                const bool ok = arm.SelfTest_MoveL(q0, pose_t, &q_traj, &rep, &time_result);
                total++;
                if (ok) {
                    pass++;
                    update_agg(rep);
                    SmoothnessMetrics sm;
                    std::string smooth_error;
                    if (ComputeSmoothnessMetrics(arm, time_result, std::max(0.002, cfg.dt * 0.5), &sm, &smooth_error)) {
                        smoothness_acc.Add(sm);
                    }
                } else {
                    fail++;
                    if (printed < cfg.movel_sweep_max_fails_to_print) {
                        printed++;
                        std::cout << "[SimDiag][MoveL_Sweep][FAIL] k=" << k
                                  << " dir=[" << d.transpose() << "]"
                                  << " step=" << step
                                  << " reason=" << rep.reason << "\n";
                        PrintVecLine("  q_start_hw", q0);
                        PrintVecLine("  pose0", pose0);
                        PrintVecLine("  pose_target", pose_t);
                    }
                }
            }
        }
    }

    // final progress
    print_progress(cfg.movel_sweep_samples);

    std::cout << "[SimDiag][MoveL_Sweep] total=" << total
              << " pass=" << pass
              << " fail=" << fail
              << " skipped_samples=" << skipped_samples
              << " fail_rate=" << (total>0 ? (double)fail/(double)total : 0.0)
              << " max_v_ratio=" << max_vr
              << " max_a_ratio=" << max_ar
              << " max_j_ratio=" << max_jr
              << " min_sigma=" << min_sigma
              << " min_q_margin=" << min_margin
              << " max_line_dev=" << max_line_dev
              << " max_rot_err=" << max_rot_err
              << "\n" << std::flush;

    RobotArm::PlanReport rep;
    rep.ok = (fail == 0);
    rep.reason = rep.ok ? "ok" : "movel_sweep_failed";
    rep.time_backend = arm.Get_Time_Parameterization_Backend_Name();
    rep.max_v_ratio = max_vr;
    rep.max_a_ratio = max_ar;
    rep.max_j_ratio = max_jr;
    rep.min_sigma = min_sigma;
    rep.min_q_margin = min_margin;
    rep.max_line_dev_m = max_line_dev;
    rep.max_rot_err_rad = max_rot_err;
    const SmoothnessMetrics agg_smoothness = smoothness_acc.Finalize();
    AuditCounters counters;
    counters.total = total;
    counters.pass = pass;
    counters.fail = fail;
    counters.skipped = skipped_samples;
    counters.attempted = total + skipped_samples;
    AppendCsvRow(cfg.csv_path, cs.name, "MoveL_Sweep", rep, &agg_smoothness, &counters);

    return (fail == 0);
}

static bool RunMoveCWorkspaceSweep(RobotArm& arm, const Config& cfg_in, const Case& cs) {
    const bool enabled = cfg_in.movec_workspace_sweep || getenv_bool("SIMDIAG_MOVEC_SWEEP", false);
    if (!enabled) return true;

    const int samples = std::max(10, getenv_int("SIMDIAG_MOVEC_SWEEP_SAMPLES", cfg_in.movec_sweep_samples));
    const int max_print = std::max(1, getenv_int("SIMDIAG_MOVEC_SWEEP_PRINT_FAILS", cfg_in.movec_sweep_max_fails_to_print));
    const double max_runtime_s = std::max(0.0, getenv_double("SIMDIAG_MOVEC_SWEEP_MAX_RUNTIME_S", 0.0));

    Eigen::VectorXd qlo = cs.q_start_hw, qhi = cs.q_start_hw;
    if (cfg_in.qmin_hw.size() == 6 && cfg_in.qmax_hw.size() == 6) {
        qlo = cfg_in.qmin_hw;
        qhi = cfg_in.qmax_hw;
    } else {
        qlo = cs.q_start_hw.array() - 0.8;
        qhi = cs.q_start_hw.array() + 0.8;
    }

    std::mt19937 rng(20260311);
    int total = 0, pass = 0, fail = 0, skipped = 0, printed = 0, attempted = 0;
    bool timed_out = false;
    SmoothnessAccumulator smoothness_acc;
    const auto t0 = std::chrono::steady_clock::now();

    std::cout << "[SimDiag][MoveC_Sweep] samples=" << samples
              << " max_runtime_s=" << max_runtime_s << "\n";

    for (int k = 0; k < samples; ++k) {
        if (max_runtime_s > 0.0) {
            const auto now = std::chrono::steady_clock::now();
            const double elapsed_s =
                std::chrono::duration_cast<std::chrono::duration<double>>(now - t0).count();
            if (elapsed_s >= max_runtime_s) {
                timed_out = true;
                break;
            }
        }

        attempted++;
        const Eigen::VectorXd q0 = SampleUniform6(rng, qlo, qhi);
        Eigen::VectorXd q_via = q0;
        Eigen::VectorXd q_end = q0;
        q_via[0] += 0.05; q_via[1] -= 0.06; q_via[2] += 0.07; q_via[3] += 0.03; q_via[4] += 0.02;
        q_end[0] += 0.09; q_end[1] -= 0.11; q_end[2] += 0.13; q_end[3] += 0.05; q_end[4] += 0.03;

        Eigen::VectorXd via_pose;
        Eigen::VectorXd end_pose;
        double scale = 0.0;
        if (!FindReachableMoveCArc(arm, q0, q_via, q_end, &via_pose, &end_pose, &scale)) {
            skipped++;
            continue;
        }

        Eigen::MatrixXd q_traj;
        RobotArm::PlanReport rep;
        robot::TimeParameterizationResult time_result;
        const bool ok = arm.SelfTest_MoveC(q0, via_pose, end_pose, &q_traj, &rep, &time_result);
        total++;
        if (ok) {
            pass++;
            SmoothnessMetrics sm;
            std::string smooth_error;
            if (ComputeSmoothnessMetrics(arm, time_result, std::max(0.002, cfg_in.dt * 0.5), &sm, &smooth_error)) {
                smoothness_acc.Add(sm);
            }
        } else {
            fail++;
            if (printed++ < max_print) {
                std::cout << "[SimDiag][MoveC_Sweep][FAIL] k=" << k
                      << " scale=" << scale
                      << " reason=" << rep.reason << "\n";
                PrintVecLine("  q_start_hw", q0);
            }
        }
    }

    const SmoothnessMetrics agg_smoothness = smoothness_acc.Finalize();
    std::cout << "[SimDiag][MoveC_Sweep] total=" << total
              << " pass=" << pass
              << " fail=" << fail
              << " skipped=" << skipped
              << " attempted=" << attempted
              << " timed_out=" << (timed_out ? 1 : 0)
              << " max_abs_ddq=" << agg_smoothness.max_abs_ddq
              << " max_abs_jerk_proxy=" << agg_smoothness.max_abs_jerk_proxy
              << " max_ddq_peak_density=" << agg_smoothness.ddq_peak_density
              << " max_jerk_flip_density=" << agg_smoothness.jerk_sign_flip_density
              << "\n";

    RobotArm::PlanReport rep;
    rep.ok = (fail == 0) && !timed_out;
    rep.reason = rep.ok ? "ok" : (timed_out ? "movec_sweep_timeout" : "movec_sweep_failed");
    rep.time_backend = arm.Get_Time_Parameterization_Backend_Name();
    AuditCounters counters;
    counters.total = total;
    counters.pass = pass;
    counters.fail = fail;
    counters.attempted = attempted;
    counters.skipped = skipped;
    AppendCsvRow(cfg_in.csv_path, cs.name, "MoveC_Sweep", rep, &agg_smoothness, &counters);
    return rep.ok;
}


bool RunOne(RobotArm& arm, const Config& cfg_in, const Case& cs) {
    if (!cfg_in.enable) return true;

    Config cfg = cfg_in;
    const char* trace_dir_env = getenv_cstr("SIMDIAG_TRACE_DIR");
    const std::string trace_dir = trace_dir_env ? std::string(trace_dir_env) : default_output_subdir("simdiag_traces");

    // Allow env to inject joint sampling ranges for sweeps
    (void)parse_vec6_env("SIMDIAG_QMIN_HW", cfg.qmin_hw);
    (void)parse_vec6_env("SIMDIAG_QMAX_HW", cfg.qmax_hw);

    std::cout << "[SimDiag] Running: " << cs.name << "\n";
    PrintVecLine("q_start_hw", cs.q_start_hw);
    PrintVecLine("target_pose", cs.tool_pose_target);

    ApplyIKParamsFromEnvOrCfg(arm, cfg);
    arm.Set_Cartesian_Tolerances(2e-3, 2e-3);

    // Make sure Cartesian time-scaling is well-conditioned (avoid huge N when tcp_a_lin_ is unset)
    arm.Set_Cartesian_TCP_Speed_Limits(0.20, 0.60);   // m/s, rad/s
    arm.Set_Cartesian_TCP_Limits(0.20, 0.80, 3.0);    // v,a,j (linear)  [j is optional in current planner]
    arm.Enable_Cartesian_TCP_Speed_Limit(true);
    // Enable planner logs when debugging (MoveL will print knot failure details)
    arm.Set_CartPlan_Log(true, 1);

    std::cout << "[SimDiag] FK<->Pose roundtrip check at q_start_hw:\n";
    arm.Check_FK_Pose_SE3_Roundtrip(cs.q_start_hw);

    // Optional: IK / Jacobian consistency checks (enabled by env)
    (void)RunIKConsistencyCheck(arm, cfg);
    (void)RunJacobianTcpCheck(arm, cfg, cs);

    if (getenv_bool("SIMDIAG_REPLAY_CASE102", false)) {
        Eigen::VectorXd replay_q_start_hw = cs.q_start_hw;
        Eigen::VectorXd replay_pose_target = cs.tool_pose_target;

        Eigen::VectorXd env_q_start_hw(6);
        if (parse_vec6_env("SIMDIAG_REPLAY_Q_START_HW", env_q_start_hw)) {
            replay_q_start_hw = env_q_start_hw;
        }

        Eigen::VectorXd env_pose_now(6);
        Eigen::VectorXd env_base_delta(6);
        const bool has_env_pose_now = parse_vec6_env("SIMDIAG_REPLAY_POSE_NOW", env_pose_now);
        const bool has_env_base_delta = parse_vec6_env("SIMDIAG_REPLAY_BASE_DELTA", env_base_delta);
        const bool replay_target_from_qstart =
            getenv_bool("CASE102_REPLAY_TARGET_FROM_QSTART", true);

        Eigen::VectorXd replay_pose_start_from_q(6);
        bool replay_pose_start_from_q_valid = false;
        if (replay_q_start_hw.size() == 6 && replay_q_start_hw.allFinite()) {
            replay_pose_start_from_q = arm.Where_Is_Tool(replay_q_start_hw);
            replay_pose_start_from_q_valid =
                (replay_pose_start_from_q.size() == 6 && replay_pose_start_from_q.allFinite());
        }

        if (has_env_base_delta) {
            // Keep replay target generation consistent with the model FK at q_start.
            // This avoids tiny pose_now rounding mismatches that can trigger strict-line
            // false rejects for axis-aligned translation tests.
            if (replay_target_from_qstart && replay_pose_start_from_q_valid) {
                replay_pose_target = replay_pose_start_from_q + env_base_delta;
            } else if (has_env_pose_now) {
                replay_pose_target = env_pose_now + env_base_delta;
            } else if (replay_pose_start_from_q_valid) {
                replay_pose_target = replay_pose_start_from_q + env_base_delta;
            }
        } else if (has_env_pose_now) {
            replay_pose_target = env_pose_now;
        }

        (void)RunCase102Replay(arm, replay_q_start_hw, replay_pose_target, trace_dir, cfg.dt);
    }

    const bool skip_golden = getenv_bool("SIMDIAG_SKIP_GOLDEN", false);
    const bool only_movel_10cm = getenv_bool("SIMDIAG_ONLY_MOVEL_10CM", false);


    // --- Golden tests ---
    // 1mm step (should be trivially solvable if IK is alive)
    if (!skip_golden && !only_movel_10cm) {
        Eigen::VectorXd pose0 = arm.Where_Is_Tool(cs.q_start_hw);
        Eigen::VectorXd pose_t = pose0;
        pose_t[0] -= 0.001;
        RobotArm::PlanReport rep;
        robot::TimeParameterizationResult time_result;
        RunOneMoveL(arm, cs.q_start_hw, pose_t, "MoveL_1mm", &rep, &time_result);
        AppendCsvRow(cfg.csv_path, cs.name, "MoveL_1mm", rep);
        ExportTrajectoryTraceCsv(trace_dir, cs.name, "MoveL_1mm", arm, time_result, std::max(0.002, cfg.dt * 0.5));
        ExportTrajectoryKnotCsv(trace_dir, cs.name, "MoveL_1mm", time_result);
        ExportTrajectorySegmentShapeCsv(trace_dir, cs.name, "MoveL_1mm", arm, time_result);
    }
    // 10cm test: your reported failing case
    {
        RobotArm::PlanReport rep;
        robot::TimeParameterizationResult time_result;
        RunOneMoveL(arm, cs.q_start_hw, cs.tool_pose_target, "MoveL_10cm", &rep, &time_result);
        AppendCsvRow(cfg.csv_path, cs.name, "MoveL_10cm", rep);
        ExportTrajectoryTraceCsv(trace_dir, cs.name, "MoveL_10cm", arm, time_result, std::max(0.002, cfg.dt * 0.5));
        ExportTrajectoryKnotCsv(trace_dir, cs.name, "MoveL_10cm", time_result);
        ExportTrajectorySegmentShapeCsv(trace_dir, cs.name, "MoveL_10cm", arm, time_result);
    }

    // Reachable arc examples for MoveC diagnosis and simplification tuning.
    if (!skip_golden && !only_movel_10cm) {
        robot::IkTaskMode movec_ik_mode = robot::IkTaskMode::Full6D;
        const bool has_mode_override = ParseOptionalMoveCIkModeFromEnv(&movec_ik_mode);
        const bool movec_ab_compare = getenv_bool("SIMDIAG_MOVEC_IK_AB", false);

        auto run_move_c_case = [&](const std::string& test_name,
                                   const Eigen::VectorXd& via_pose,
                                   const Eigen::VectorXd& end_pose,
                                   bool override_ik_mode,
                                   robot::IkTaskMode ik_mode) {
            RobotArm::PlanReport rep;
            robot::TimeParameterizationResult time_result;
            RunOneMoveC(arm,
                        cs.q_start_hw,
                        via_pose,
                        end_pose,
                        test_name.c_str(),
                        &rep,
                        &time_result,
                        override_ik_mode,
                        ik_mode);
            AppendCsvRow(cfg.csv_path, cs.name, test_name, rep);
            ExportTrajectoryTraceCsv(trace_dir,
                                     cs.name,
                                     test_name,
                                     arm,
                                     time_result,
                                     std::max(0.002, cfg.dt * 0.5));
        };

        auto make_arc_poses = [&](const Eigen::VectorXd& q_via,
                                  const Eigen::VectorXd& q_end,
                                  Eigen::VectorXd* via_pose_out,
                                  Eigen::VectorXd* end_pose_out) {
            *via_pose_out = arm.Where_Is_Tool(q_via);
            *end_pose_out = arm.Where_Is_Tool(q_end);
        };

        Eigen::VectorXd q_via_default = cs.q_start_hw;
        Eigen::VectorXd q_end_default = cs.q_start_hw;
        q_via_default[0] += 0.02; q_via_default[1] -= 0.02; q_via_default[2] += 0.02; q_via_default[3] += 0.01;
        q_end_default[0] += 0.04; q_end_default[1] -= 0.04; q_end_default[2] += 0.04; q_end_default[3] += 0.02;

        Eigen::VectorXd q_via_long = cs.q_start_hw;
        Eigen::VectorXd q_end_long = cs.q_start_hw;
        q_via_long[0] += 0.05; q_via_long[1] -= 0.06; q_via_long[2] += 0.07; q_via_long[3] += 0.03; q_via_long[4] += 0.02;
        q_end_long[0] += 0.09; q_end_long[1] -= 0.11; q_end_long[2] += 0.13; q_end_long[3] += 0.05; q_end_long[4] += 0.03;

        Eigen::VectorXd via_pose_default;
        Eigen::VectorXd end_pose_default;
        Eigen::VectorXd via_pose_long;
        Eigen::VectorXd end_pose_long;
        make_arc_poses(q_via_default, q_end_default, &via_pose_default, &end_pose_default);
        double long_arc_scale = 0.0;
        const bool long_arc_ok =
            FindReachableMoveCArc(arm,
                                  cs.q_start_hw,
                                  q_via_long,
                                  q_end_long,
                                  &via_pose_long,
                                  &end_pose_long,
                                  &long_arc_scale);

        if (movec_ab_compare) {
            const robot::IkTaskMode modes[] = {
                robot::IkTaskMode::PositionOnly,
                robot::IkTaskMode::HoldOrientation,
                robot::IkTaskMode::Full6D,
            };
            for (robot::IkTaskMode mode : modes) {
                run_move_c_case(std::string("MoveC_Mode_") + IkTaskModeName(mode),
                                via_pose_default,
                                end_pose_default,
                                true,
                                mode);
            }
        } else {
            const std::string test_name = has_mode_override
                                              ? std::string("MoveC_") + IkTaskModeName(movec_ik_mode)
                                              : std::string("MoveC_Default");
            run_move_c_case(test_name, via_pose_default, end_pose_default, has_mode_override, movec_ik_mode);
        }

        if (long_arc_ok) {
            std::cout << "[SimDiag][MoveC_LongArc] reachable_scale=" << long_arc_scale << "\n";
            run_move_c_case("MoveC_LongArc", via_pose_long, end_pose_long, has_mode_override, movec_ik_mode);
        } else {
            RobotArm::PlanReport rep;
            rep.ok = false;
            rep.reason = "failed_to_construct_reachable_long_arc";
            rep.time_backend = arm.Get_Time_Parameterization_Backend_Name();
            AppendCsvRow(cfg.csv_path, cs.name, "MoveC_LongArc", rep);
            std::cout << "[SimDiag][MoveC_LongArc] ok=0 reason=failed_to_construct_reachable_long_arc\n";
        }
    }

    // --- batch checks ---
    std::cout << "[SimDiag] Stage: batch_checks_begin\n" << std::flush;
    (void)RunPtpGlobalAudit(arm, cfg, cs);
    (void)RunMoveJGlobalAudit(arm, cfg, cs);
    (void)RunMoveLGlobalAudit(arm, cfg, cs);
    (void)RunRandomDirectionDistanceBenchmark(arm, cfg, cs);
    (void)RunIKWorkspaceByReachablePose(arm, cfg, cs);
    (void)RunMoveLWorkspaceSweep(arm, cfg, cs);
    (void)RunMoveJSweep(arm, cfg, cs);
    (void)RunMoveCWorkspaceSweep(arm, cfg, cs);
    RunOfflineRtReplay(arm, cfg, cs);
    std::cout << "[SimDiag] Stage: batch_checks_end\n" << std::flush;

    return true;
}

} // namespace SimDiag
