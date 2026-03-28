#include <atomic>
#include <csignal>
#include <chrono>
#include <cmath>
#include <cctype>
#include <cstdio>
#include <ctime>
#include <algorithm>
#include <thread>
#include <iostream>
#include <vector>
#include <array>
#include <tuple>
#include <fstream>
#include <iomanip>
#include <filesystem>
#include <map>
#include <mutex>
#include <limits>
#include <sstream>
#include <cstdlib>
#include <cstring>
#include <termios.h>
#include <unistd.h>
#include <sys/select.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <pthread.h>
#include <sched.h>

// Web UI (header-only)
#include "include/httplib.h"

#include "opencv2/opencv.hpp"
#include "opencv2/aruco.hpp"
#include "opencv2/aruco/charuco.hpp"
#include "onnxruntime_yolo.hpp"

#include "debug.hpp"
#include "ethercat.hpp"
#include "robot/robot_app_motion_facade.hpp"

#include <Eigen/Geometry>

#include "sim_diagnostics.hpp"
// #include "tcp.hpp"
#include "plc_comm_worker.hpp"
#include "cimswxy_math.hpp"
#include "shape_recognition.hpp"
#include "vision/handeye_result_user10.hpp"
#include "luminwave_d3c_rgbd.hpp"
#include "fake_servo_plant.hpp"
#include "traj_logger.hpp"
#include <memory>

using RobotArm = robot::RobotAppMotionFacade;
using RobotArmType = robot::RobotArmType;

static inline double RotErrAngleAxis(const Eigen::Matrix3d &Rrel)
{
    Eigen::AngleAxisd aa(Rrel);
    double ang = std::abs(aa.angle());
    if (!std::isfinite(ang))
        ang = std::numeric_limits<double>::infinity();
    return ang;
}

// Parse 6 doubles from env (space/comma/semicolon separated, optional brackets).
// Returns true if parsed 6 values. Extra values are ignored (with a warning).
static inline bool ParseEnvVector6(const char *env_name, Eigen::VectorXd &out)
{
    const char *s = std::getenv(env_name);
    if (!s || !*s)
        return false;

    std::string str(s);
    for (auto &ch : str)
    {
        if (ch == ',' || ch == ';')
            ch = ' ';
        if (ch == '[' || ch == ']' || ch == '(' || ch == ')' || ch == '{' || ch == '}')
            ch = ' ';
    }

    std::stringstream ss(str);
    Eigen::VectorXd v(6);
    for (int i = 0; i < 6; ++i)
    {
        if (!(ss >> v[i]))
            return false;
    }

    // warn extra tokens
    double extra_val = 0.0;
    if (ss >> extra_val)
        std::cerr << "[SIMDIAG][WARN] " << env_name << " has more than 6 numbers; extra values are ignored." << std::endl;

    if (!v.allFinite())
        return false;
    out = v;
    return true;
}

static inline bool InferJointSignFromUrdfAxis(const std::string& urdf_path,
                                              Eigen::VectorXd& out,
                                              std::string* error = nullptr)
{
    std::ifstream ifs(urdf_path);
    if (!ifs.is_open())
    {
        if (error)
            *error = "cannot open urdf: " + urdf_path;
        return false;
    }
    std::string xml((std::istreambuf_iterator<char>(ifs)),
                    std::istreambuf_iterator<char>());
    if (xml.empty())
    {
        if (error)
            *error = "urdf is empty: " + urdf_path;
        return false;
    }

    out = Eigen::VectorXd::Ones(6);
    for (int i = 0; i < 6; ++i)
    {
        const std::string joint_name = "joint" + std::to_string(i + 1);
        const std::string name_token = "name=\"" + joint_name + "\"";
        const std::size_t name_pos = xml.find(name_token);
        if (name_pos == std::string::npos)
        {
            if (error)
                *error = "joint block not found in urdf: " + joint_name;
            return false;
        }
        const std::size_t joint_open = xml.rfind("<joint", name_pos);
        const std::size_t joint_close = xml.find("</joint>", name_pos);
        if (joint_open == std::string::npos || joint_close == std::string::npos || joint_close <= joint_open)
        {
            if (error)
                *error = "joint block parse failed in urdf: " + joint_name;
            return false;
        }
        const std::string joint_block =
            xml.substr(joint_open, (joint_close + std::strlen("</joint>")) - joint_open);

        const std::size_t axis_tag = joint_block.find("<axis");
        if (axis_tag == std::string::npos)
        {
            out[i] = 1.0;
            continue;
        }
        const std::size_t xyz_key = joint_block.find("xyz", axis_tag);
        const std::size_t eq_pos = (xyz_key == std::string::npos) ? std::string::npos : joint_block.find('=', xyz_key);
        const std::size_t quote_l = (eq_pos == std::string::npos) ? std::string::npos : joint_block.find('"', eq_pos);
        const std::size_t quote_r = (quote_l == std::string::npos) ? std::string::npos : joint_block.find('"', quote_l + 1);
        if (xyz_key == std::string::npos || eq_pos == std::string::npos ||
            quote_l == std::string::npos || quote_r == std::string::npos || quote_r <= quote_l + 1)
        {
            if (error)
                *error = "axis xyz parse failed for " + joint_name;
            return false;
        }
        std::string axis_str = joint_block.substr(quote_l + 1, quote_r - quote_l - 1);
        for (auto& ch : axis_str)
        {
            if (ch == ',' || ch == ';')
                ch = ' ';
        }
        std::stringstream ss(axis_str);
        Eigen::Vector3d axis = Eigen::Vector3d::Zero();
        if (!(ss >> axis[0] >> axis[1] >> axis[2]))
        {
            if (error)
                *error = "failed to parse axis xyz for " + joint_name + ": " + axis_str;
            return false;
        }
        int dom_axis = 0;
        const double dom_abs = axis.cwiseAbs().maxCoeff(&dom_axis);
        if (!(dom_abs > 1e-6) || !std::isfinite(dom_abs))
        {
            if (error)
                *error = "invalid axis norm for " + joint_name + ": " + axis_str;
            return false;
        }
        out[i] = (axis[dom_axis] >= 0.0) ? 1.0 : -1.0;
    }
    return true;
}

// =========================
// Offline validation helpers
// =========================
static Eigen::Matrix4d MDH_Transform(double theta, double d, double a, double alpha)
{
    const double ct = std::cos(theta), st = std::sin(theta);
    const double ca = std::cos(alpha), sa = std::sin(alpha);

    Eigen::Matrix4d T = Eigen::Matrix4d::Identity();
    // Modified DH: RotZ(theta) * TransZ(d) * TransX(a) * RotX(alpha)
    T(0, 0) = ct;
    T(0, 1) = -st * ca;
    T(0, 2) = st * sa;
    T(0, 3) = a * ct;
    T(1, 0) = st;
    T(1, 1) = ct * ca;
    T(1, 2) = -ct * sa;
    T(1, 3) = a * st;
    T(2, 0) = 0;
    T(2, 1) = sa;
    T(2, 2) = ca;
    T(2, 3) = d;
    return T;
}

static Eigen::Matrix4d FK_MDH_6R(const Eigen::VectorXd &q_model)
{
    // MDH 表（alpha(i-1), a(i-1), d(i), theta(i)=0）

    Eigen::VectorXd alpha(6), a(6), d(6), th0(6);
    alpha << 0.0, M_PI / 2, 0.0, M_PI / 2, -M_PI / 2, M_PI / 2;
    a << 0.0, 0.31208, 1.15051, 0.23272, 0.0, 0.0;
    d << 0.70100, 0.0, 0.0, 2.06441, 0.0, 0.17750;
    th0.setZero();

    Eigen::Matrix4d T = Eigen::Matrix4d::Identity();
    for (int i = 0; i < 6; ++i)
        T = T * MDH_Transform(q_model[i] + th0[i], d[i], a[i], alpha[i]);
    return T;
}

static void PrintPlanReport(const std::string &tag, const RobotArm::PlanReport &r)
{
    std::cout << "[selftest][" << tag << "] ok=" << (r.ok ? 1 : 0)
              << " reason=" << (r.reason.empty() ? "(none)" : r.reason)
              << " backend=" << (r.time_backend.empty() ? "unknown" : r.time_backend)
              << " max_v_ratio=" << r.max_v_ratio
              << " max_a_ratio=" << r.max_a_ratio
              << " max_j_ratio=" << r.max_j_ratio
              << " min_sigma=" << r.min_sigma
              << " min_q_margin(rad)=" << r.min_q_margin
              << " max_line_dev(m)=" << r.max_line_dev_m
              << " max_rot_err(rad)=" << r.max_rot_err_rad
              << " N=" << r.N
              << " dt=" << r.dt
              << std::endl;
}

// ========== RT 命令/反馈日志==========
// 说明：RT 线程只写入预分配缓冲区（无锁/无IO）；非 RT 线程在测试结束后落盘到 CSV。
struct RtCsvSample
{
    double t{0.0};
    double dt{0.0};
    std::array<double, 6> q_meas{};
    std::array<double, 6> q_cmd{};
    std::array<double, 6> err{};
    std::array<double, 6> dq_meas{};
    std::array<double, 6> dq_cmd{};
    double err_inf{0.0};

    // ---- extended evidence fields ----
    // Whether motion is active when this sample is taken (1) or not (0)
    int motion_active{0};
    // feedback pipeline pending time (microseconds), sampled atomically in RT thread
    double fb_pending_us{0.0};
    // time spent waiting for internal locks (microseconds), sampled atomically in RT thread
    double lock_wait_us{0.0};
    // adaptive RT tracking blend factor (1.0=full command, lower=more damping)
    double track_blend{1.0};
    // planned joint target in hardware space (planner output)
    std::array<double, 6> q_plan{};
    // actual joint command sent to drives (after any OTG/downsample)
    std::array<double, 6> q_send{};
    // output joint velocity corresponding to q_send (difference / dt)
    std::array<double, 6> dq_out{};

    RtCsvSample()
    {
        const double nan = std::numeric_limits<double>::quiet_NaN();
        q_plan.fill(nan);
        q_send.fill(nan);
        dq_out.fill(nan);
    }
};

static std::atomic<bool> g_rtlog_enable{false};
static std::atomic<size_t> g_rtlog_n{0};
static const std::filesystem::path &RuntimeOutputDir()
{
    static const std::filesystem::path out_dir = []() {
        const char *env_dir = std::getenv("ROBOT_OUTPUT_DIR");
        std::filesystem::path dir = (env_dir && *env_dir)
                                        ? std::filesystem::path(env_dir)
                                        : (std::filesystem::path(__FILE__).parent_path() / "runtime_records" / "test_outputs");
        std::error_code ec;
        std::filesystem::create_directories(dir, ec);
        if (ec)
        {
            std::cerr << "[main][warn] failed to create output dir: " << dir
                      << " err=" << ec.message() << "\n";
            return std::filesystem::path(".");
        }
        return dir;
    }();
    return out_dir;
}

static std::string RuntimeOutputPath(const std::string &filename)
{
    return (RuntimeOutputDir() / filename).string();
}

static void EnsureParentDirectory(const std::string &path)
{
    const std::filesystem::path parent = std::filesystem::path(path).parent_path();
    if (parent.empty())
        return;
    std::error_code ec;
    std::filesystem::create_directories(parent, ec);
    if (ec)
    {
        std::cerr << "[main][warn] failed to create parent dir: " << parent
                  << " err=" << ec.message() << "\n";
    }
}

static std::string g_rtlog_path = RuntimeOutputPath("rt_run.csv");
// Human-readable tag for the current capture, mirrored to HMI and meta file.
static std::string g_rtlog_label = "idle";
static inline bool EnvBoolEnabled(const char* key, bool default_value);

static bool PlannerEvalEnabled()
{
    static const bool enabled =
        EnvBoolEnabled("ROBOT_PLAN_EVAL_ENABLE", false) ||
        EnvBoolEnabled("ROBOT_JOINT_TRACE_ENABLE", false);
    return enabled;
}

static std::atomic<bool> auto_active{false};
static std::atomic<bool> auto_dumped{false};
static std::chrono::steady_clock::time_point deadline;

// 容量：按 8ms 周期，200000 点 ≈ 1600 秒，够用；写满则自动截断。
static constexpr size_t kRtLogCap = 200000;
static std::vector<RtCsvSample> g_rtlog_buf(kRtLogCap);

struct PlannerEvalJointStats
{
    size_t n_plan_track{0};
    size_t n_send_track{0};
    size_t n_plan_send{0};
    double sumsq_plan_track{0.0};
    double sumsq_send_track{0.0};
    double sumsq_plan_send{0.0};
    double maxabs_plan_track{0.0};
    double maxabs_send_track{0.0};
    double maxabs_plan_send{0.0};
    double maxabs_dq_plan{0.0};
    double maxabs_dq_send{0.0};
    double q_meas_min{std::numeric_limits<double>::infinity()};
    double q_meas_max{-std::numeric_limits<double>::infinity()};
};

static void DumpPlannerEvalArtifacts(const std::string &path, size_t keep_begin, size_t keep_end)
{
    if (!PlannerEvalEnabled())
        return;
    if (keep_end <= keep_begin || keep_end > kRtLogCap)
        return;

    size_t eval_begin = keep_begin;
    size_t eval_end = keep_end;
    bool any_active = false;
    size_t first_active = 0;
    size_t last_active = 0;
    for (size_t k = keep_begin; k < keep_end; ++k)
    {
        if (g_rtlog_buf[k].motion_active != 0)
        {
            if (!any_active)
                first_active = k;
            last_active = k;
            any_active = true;
        }
    }
    if (any_active)
    {
        const size_t pre_rows = 25;   // ~0.2s @ 8ms
        const size_t post_rows = 150; // ~1.2s @ 8ms
        eval_begin = (first_active > pre_rows) ? (first_active - pre_rows) : keep_begin;
        eval_end = std::min(keep_end, last_active + post_rows + 1);
    }
    if (eval_end <= eval_begin)
        return;

    const std::string trace_path = path + ".joint_trace.csv";
    EnsureParentDirectory(trace_path);
    std::ofstream trace(trace_path);
    if (trace.is_open())
    {
        trace.setf(std::ios::fixed);
        trace.precision(9);
        trace << "t,dt,motion_active";
        for (int i = 0; i < 6; ++i) trace << ",q_meas" << i;
        for (int i = 0; i < 6; ++i) trace << ",q_plan" << i;
        for (int i = 0; i < 6; ++i) trace << ",q_send" << i;
        for (int i = 0; i < 6; ++i) trace << ",plan_track_err" << i;
        for (int i = 0; i < 6; ++i) trace << ",send_track_err" << i;
        trace << "\n";
        for (size_t k = eval_begin; k < eval_end; ++k)
        {
            const auto &s = g_rtlog_buf[k];
            trace << s.t << "," << s.dt << "," << s.motion_active;
            for (int i = 0; i < 6; ++i) trace << "," << s.q_meas[i];
            for (int i = 0; i < 6; ++i) trace << "," << s.q_plan[i];
            for (int i = 0; i < 6; ++i) trace << "," << s.q_send[i];
            for (int i = 0; i < 6; ++i)
            {
                const bool valid = std::isfinite(s.q_plan[i]) && std::isfinite(s.q_meas[i]);
                trace << "," << (valid ? (s.q_plan[i] - s.q_meas[i]) : std::numeric_limits<double>::quiet_NaN());
            }
            for (int i = 0; i < 6; ++i)
            {
                const bool valid = std::isfinite(s.q_send[i]) && std::isfinite(s.q_meas[i]);
                trace << "," << (valid ? (s.q_send[i] - s.q_meas[i]) : std::numeric_limits<double>::quiet_NaN());
            }
            trace << "\n";
        }
    }

    std::array<PlannerEvalJointStats, 6> stats{};
    std::array<double, 6> prev_q_plan{};
    std::array<double, 6> prev_q_send{};
    std::array<uint8_t, 6> prev_plan_valid{};
    std::array<uint8_t, 6> prev_send_valid{};
    size_t rows = 0;
    size_t active_rows = 0;
    double t0 = std::numeric_limits<double>::quiet_NaN();
    double t1 = std::numeric_limits<double>::quiet_NaN();
    double dt_sum = 0.0;
    size_t dt_count = 0;
    double dt_max = 0.0;
    double err_inf_max = 0.0;

    for (size_t k = eval_begin; k < eval_end; ++k)
    {
        const auto &s = g_rtlog_buf[k];
        if (rows == 0)
            t0 = s.t;
        t1 = s.t;
        ++rows;
        if (s.motion_active != 0)
            ++active_rows;
        if (std::isfinite(s.dt) && s.dt > 0.0)
        {
            dt_sum += s.dt;
            ++dt_count;
            dt_max = std::max(dt_max, s.dt);
        }
        if (std::isfinite(s.err_inf))
            err_inf_max = std::max(err_inf_max, std::abs(s.err_inf));

        for (int i = 0; i < 6; ++i)
        {
            if (std::isfinite(s.q_meas[i]))
            {
                stats[i].q_meas_min = std::min(stats[i].q_meas_min, s.q_meas[i]);
                stats[i].q_meas_max = std::max(stats[i].q_meas_max, s.q_meas[i]);
            }

            if (std::isfinite(s.q_plan[i]) && std::isfinite(s.q_meas[i]))
            {
                const double e = s.q_plan[i] - s.q_meas[i];
                const double ae = std::abs(e);
                stats[i].maxabs_plan_track = std::max(stats[i].maxabs_plan_track, ae);
                stats[i].sumsq_plan_track += e * e;
                ++stats[i].n_plan_track;
            }
            if (std::isfinite(s.q_send[i]) && std::isfinite(s.q_meas[i]))
            {
                const double e = s.q_send[i] - s.q_meas[i];
                const double ae = std::abs(e);
                stats[i].maxabs_send_track = std::max(stats[i].maxabs_send_track, ae);
                stats[i].sumsq_send_track += e * e;
                ++stats[i].n_send_track;
            }
            if (std::isfinite(s.q_plan[i]) && std::isfinite(s.q_send[i]))
            {
                const double e = s.q_plan[i] - s.q_send[i];
                const double ae = std::abs(e);
                stats[i].maxabs_plan_send = std::max(stats[i].maxabs_plan_send, ae);
                stats[i].sumsq_plan_send += e * e;
                ++stats[i].n_plan_send;
            }

            if (std::isfinite(s.q_plan[i]) && prev_plan_valid[i] && std::isfinite(s.dt) && s.dt > 1e-8)
            {
                const double dq = (s.q_plan[i] - prev_q_plan[i]) / s.dt;
                stats[i].maxabs_dq_plan = std::max(stats[i].maxabs_dq_plan, std::abs(dq));
            }
            prev_q_plan[i] = s.q_plan[i];
            prev_plan_valid[i] = std::isfinite(s.q_plan[i]) ? 1u : 0u;

            if (std::isfinite(s.q_send[i]) && prev_send_valid[i] && std::isfinite(s.dt) && s.dt > 1e-8)
            {
                const double dq = (s.q_send[i] - prev_q_send[i]) / s.dt;
                stats[i].maxabs_dq_send = std::max(stats[i].maxabs_dq_send, std::abs(dq));
            }
            prev_q_send[i] = s.q_send[i];
            prev_send_valid[i] = std::isfinite(s.q_send[i]) ? 1u : 0u;
        }
    }

    const auto rms_or_nan = [](double sumsq, size_t n) {
        return (n > 0) ? std::sqrt(sumsq / static_cast<double>(n))
                       : std::numeric_limits<double>::quiet_NaN();
    };
    const auto span_or_nan = [](double lo, double hi) {
        return (std::isfinite(lo) && std::isfinite(hi)) ? (hi - lo)
                                                        : std::numeric_limits<double>::quiet_NaN();
    };

    const std::string eval_csv_path = path + ".planner_eval.csv";
    std::ofstream eval_csv(eval_csv_path);
    if (eval_csv.is_open())
    {
        eval_csv.setf(std::ios::fixed);
        eval_csv.precision(9);
        eval_csv << "joint,meas_span_rad,plan_track_max_abs_rad,plan_track_rms_rad,"
                 << "send_track_max_abs_rad,send_track_rms_rad,plan_send_max_abs_rad,"
                 << "plan_send_rms_rad,max_abs_dq_plan_rad_s,max_abs_dq_send_rad_s,"
                 << "valid_plan_track,valid_send_track,valid_plan_send\n";
        for (int i = 0; i < 6; ++i)
        {
            const auto &st = stats[i];
            eval_csv << (i + 1) << ","
                     << span_or_nan(st.q_meas_min, st.q_meas_max) << ","
                     << st.maxabs_plan_track << "," << rms_or_nan(st.sumsq_plan_track, st.n_plan_track) << ","
                     << st.maxabs_send_track << "," << rms_or_nan(st.sumsq_send_track, st.n_send_track) << ","
                     << st.maxabs_plan_send << "," << rms_or_nan(st.sumsq_plan_send, st.n_plan_send) << ","
                     << st.maxabs_dq_plan << "," << st.maxabs_dq_send << ","
                     << st.n_plan_track << "," << st.n_send_track << "," << st.n_plan_send << "\n";
        }
    }

    const std::string eval_txt_path = path + ".planner_eval.txt";
    std::ofstream eval_txt(eval_txt_path);
    if (eval_txt.is_open())
    {
        eval_txt.setf(std::ios::fixed);
        eval_txt.precision(9);
        eval_txt << "source_csv=" << path << "\n";
        eval_txt << "trace_csv=" << trace_path << "\n";
        eval_txt << "summary_csv=" << eval_csv_path << "\n";
        eval_txt << "rows_eval=" << rows << "\n";
        eval_txt << "rows_active=" << active_rows << "\n";
        eval_txt << "duration_s=" << ((std::isfinite(t0) && std::isfinite(t1)) ? (t1 - t0) : 0.0) << "\n";
        eval_txt << "dt_mean_s=" << ((dt_count > 0) ? (dt_sum / static_cast<double>(dt_count)) : 0.0) << "\n";
        eval_txt << "dt_max_s=" << dt_max << "\n";
        eval_txt << "err_inf_max_rad=" << err_inf_max << "\n";
        eval_txt << "env_enable=ROBOT_PLAN_EVAL_ENABLE|ROBOT_JOINT_TRACE_ENABLE\n";
    }

    std::cout << "[plan_eval] artifacts saved: " << eval_csv_path
              << " + " << eval_txt_path << std::endl;
}

static void DumpRtLogToCsv(const std::string &path)
{
    const size_t n = std::min(g_rtlog_n.load(std::memory_order_relaxed), kRtLogCap);
    EnsureParentDirectory(path);
    std::ofstream ofs(path);
    if (!ofs.is_open())
    {
        std::cerr << "[rtlog] Failed to open: " << path << "\n";
        return;
    }
    ofs.setf(std::ios::fixed);
    ofs.precision(9);
    // header
    ofs << "t,dt";
    for (int i = 0; i < 6; i++)
        ofs << ",q_meas" << i;
    for (int i = 0; i < 6; i++)
        ofs << ",q_cmd" << i;
    for (int i = 0; i < 6; i++)
        ofs << ",err" << i;
    ofs << ",err_inf";
    for (int i = 0; i < 6; i++)
        ofs << ",dq_meas" << i;
    for (int i = 0; i < 6; i++)
        ofs << ",dq_cmd" << i;
    ofs << ",motion_active,fb_pending_us,lock_wait_us,track_blend";
    for (int i = 0; i < 6; i++)
        ofs << ",q_plan" << i;
    for (int i = 0; i < 6; i++)
        ofs << ",q_send" << i;
    for (int i = 0; i < 6; i++)
        ofs << ",dq_out" << i;
    ofs << "\n";

    bool any_active = false;
    size_t first_active = 0;
    size_t last_active = 0;
    for (size_t k = 0; k < n; ++k)
    {
        if (g_rtlog_buf[k].motion_active != 0)
        {
            if (!any_active)
                first_active = k;
            last_active = k;
            any_active = true;
        }
    }

    size_t keep_begin = 0;
    size_t keep_end = n; // [keep_begin, keep_end)
    if (any_active)
    {
        // Keep a small pre/post window so exported CSV includes settle behavior,
        // not only the strict active segment.
        const size_t pre_rows = 25;   // ~0.2s @ 8ms
        const size_t post_rows = 150; // ~1.2s @ 8ms
        keep_begin = (first_active > pre_rows) ? (first_active - pre_rows) : 0;
        keep_end = std::min(n, last_active + post_rows + 1);
    }

    size_t kept = 0;
    for (size_t k = 0; k < n; ++k)
    {
        const auto &s = g_rtlog_buf[k];
        if (k < keep_begin || k >= keep_end)
            continue;
        ofs << s.t << "," << s.dt;
        for (int i = 0; i < 6; i++)
            ofs << "," << s.q_meas[i];
        for (int i = 0; i < 6; i++)
            ofs << "," << s.q_cmd[i];
        for (int i = 0; i < 6; i++)
            ofs << "," << s.err[i];
        ofs << "," << s.err_inf;
        for (int i = 0; i < 6; i++)
            ofs << "," << s.dq_meas[i];
        for (int i = 0; i < 6; i++)
            ofs << "," << s.dq_cmd[i];
        ofs << "," << s.motion_active << "," << s.fb_pending_us << "," << s.lock_wait_us
            << "," << s.track_blend;
        for (int i = 0; i < 6; i++)
            ofs << "," << s.q_plan[i];
        for (int i = 0; i < 6; i++)
            ofs << "," << s.q_send[i];
        for (int i = 0; i < 6; i++)
            ofs << "," << s.dq_out[i];
        ofs << "\n";
        kept++;
    }
    ofs.close();
    std::cout << "[rtlog] CSV saved: " << path << " (rows=" << kept << ", raw=" << n << ")\n";

    // Save a tiny sidecar summary so each robot test has a readable index next to the raw CSV.
    std::ofstream meta(path + ".meta.txt");
    if (meta.is_open())
    {
        meta << "path=" << path << "\n";
        meta << "label=" << g_rtlog_label << "\n";
        meta << "rows_kept=" << kept << "\n";
        meta << "rows_raw=" << n << "\n";
        meta.close();
    }

    DumpPlannerEvalArtifacts(path, keep_begin, keep_end);
}

// 生成带时间戳的文件名
static std::string MakeTimestampedCsvName(const std::string &base)
{
    using namespace std::chrono;
    const auto now = system_clock::now();
    const auto tt = system_clock::to_time_t(now);
    std::tm tm{};
    localtime_r(&tt, &tm);
    char buf[128];
    std::snprintf(buf, sizeof(buf), "%s_%04d%02d%02d_%02d%02d%02d.csv",
                  base.c_str(),
                  tm.tm_year + 1900, tm.tm_mon + 1, tm.tm_mday,
                  tm.tm_hour, tm.tm_min, tm.tm_sec);
    return RuntimeOutputPath(std::string(buf));
}

static std::string LoadTextFile(const std::string &path)
{
    std::ifstream ifs(path);
    if (!ifs.is_open())
        return {};
    std::ostringstream oss;
    oss << ifs.rdbuf();
    return oss.str();
}

// ========== 全局停止信号（Ctrl+C / SIGTERM） ==========
static std::atomic<bool> g_stop_requested{false};
static constexpr double kMaxSafeTestTranslationM = 0.03;
static void signal_handler(int)
{
    g_stop_requested.store(true);
}

static void install_signal_handlers()
{
    struct sigaction sa;
    sa.sa_handler = signal_handler;
    sigemptyset(&sa.sa_mask);
    sa.sa_flags = 0;
    sigaction(SIGINT, &sa, nullptr);
    sigaction(SIGTERM, &sa, nullptr);
}

// =========================
// Minimal Web HMI (no JSON)
// =========================
static inline bool ParseCsv6(const std::string &s, std::array<double, 6> &out)
{
    std::array<double, 6> tmp{};
    size_t start = 0;
    for (int i = 0; i < 6; ++i)
    {
        const size_t end = (i == 5) ? std::string::npos : s.find(',', start);
        if (end == std::string::npos && i != 5)
            return false;
        const std::string tok = s.substr(start, (end == std::string::npos) ? std::string::npos : (end - start));
        char *p = nullptr;
        const double v = std::strtod(tok.c_str(), &p);
        if (p == tok.c_str())
            return false;
        tmp[i] = v;
        start = (end == std::string::npos) ? s.size() : (end + 1);
    }
    out = tmp;
    return true;
}

static inline bool ParseUint64Strict(const std::string& s, uint64_t* out)
{
    if (out == nullptr || s.empty())
        return false;
    char* p = nullptr;
    const unsigned long long v = std::strtoull(s.c_str(), &p, 10);
    if (p == s.c_str() || *p != '\0')
        return false;
    *out = static_cast<uint64_t>(v);
    return true;
}

static inline uint64_t SteadyNowMs()
{
    const auto now = std::chrono::steady_clock::now().time_since_epoch();
    return (uint64_t)std::chrono::duration_cast<std::chrono::milliseconds>(now).count();
}

static inline bool EnvBoolEnabled(const char* key, bool default_value = false)
{
    const char* v = std::getenv(key);
    if (!v || !*v)
        return default_value;
    if (!std::strcmp(v, "1") || !std::strcmp(v, "true") || !std::strcmp(v, "TRUE") ||
        !std::strcmp(v, "yes") || !std::strcmp(v, "on") || !std::strcmp(v, "ON"))
        return true;
    if (!std::strcmp(v, "0") || !std::strcmp(v, "false") || !std::strcmp(v, "FALSE") ||
        !std::strcmp(v, "no") || !std::strcmp(v, "off") || !std::strcmp(v, "OFF"))
        return false;
    return default_value;
}

static inline int EnvIntOrDefault(const char* key, int default_value)
{
    const char* v = std::getenv(key);
    if (!v || !*v)
        return default_value;
    char* end = nullptr;
    const long parsed = std::strtol(v, &end, 10);
    if (end == v)
        return default_value;
    return static_cast<int>(parsed);
}

static inline double EnvDoubleOrDefault(const char* key, double default_value)
{
    const char* v = std::getenv(key);
    if (!v || !*v)
        return default_value;
    char* end = nullptr;
    const double parsed = std::strtod(v, &end);
    if (end == v || !std::isfinite(parsed))
        return default_value;
    return parsed;
}

enum class ControlSource : int
{
    AutoPLC = 0,
    HMI = 1
};
static std::atomic<int> g_control_source{(int)ControlSource::HMI};

enum class UiMode : int
{
    Joint = 0,
    Cartesian = 1
};

enum class JointCmdSpace : int
{
    Hw = 0,
    Model = 1
};

enum class RtJogMode : int
{
    None = 0,
    Joint = 1,
    Cartesian = 2
};

struct UiCmd
{
    // source selection
    std::atomic<int> src_req{-1}; // 0=auto(plc), 1=hmi
    // safety gates
    std::atomic<int> start_req{0}; // allow motion in HMI
    std::atomic<int> stop_req{0};  // emergency stop (always allowed)
    std::atomic<int> clear_fault_req{0};
    // local UI mode (only affects UI semantics)
    std::atomic<int> ui_mode_req{-1}; // 0=joint, 1=cart

    // direct commands (HMI direct)
    std::atomic<int> movej_req{0};
    std::atomic<int> movel_req{0};
    // HMI trigger PLC case (run same switch-case)
    std::atomic<int> plc_case_req{0};
    std::atomic<int> plc_case_value{-1}; // desired case value

    // rtlog controls (handled in main thread)
    std::atomic<int> rtlog_start_req{0};
    std::atomic<int> rtlog_stop_req{0};
    std::atomic<int> rtlog_dump_req{0};
    std::atomic<int> speed_pct_req{-1};
    std::atomic<int> handeye_record_req{0};
    std::atomic<int> jog_joint_start_req{0};
    std::atomic<int> jog_cart_start_req{0};
    std::atomic<int> jog_stop_req{0};

    std::mutex m;
    std::array<double, 6> q_tgt{};
    JointCmdSpace q_tgt_space{JointCmdSpace::Model};
    std::array<double, 6> p_tgt{};
    std::array<double, 6> jog_joint_vel{};
    JointCmdSpace jog_joint_space{JointCmdSpace::Model};
    std::array<double, 6> jog_cart_twist{};
};

struct UiStatus
{
    std::mutex m;
    ControlSource src{ControlSource::HMI};
    UiMode ui_mode{UiMode::Joint};
    bool hmi_motion_enabled{false};
    bool motion_active{false};
    bool motion_pending{false};
    bool moving{false};
    int plc_mode{0};
    int last_hmi_plc_case{-1};
    int plc_errno{0};
    int last_errno{0};
    std::array<double, 6> q_meas{};
    std::array<double, 6> q_model{};
    std::array<double, 6> tool_pose{};
    std::array<unsigned int, 6> ec_status_word{};
    std::array<int, 6> ec_mode_display{};
    std::array<unsigned int, 6> ec_error_code{};
    std::array<int, 6> ec_following_error{};
    bool ec_comm_fault_active{false};
    int ec_fault_axis{-1};
    int ec_fault_cause{0};
    std::string ec_fault_cause_text{"none"};
    unsigned int ec_fault_flags{0};
    unsigned int ec_fault_hw_score{0};
    unsigned int ec_fault_sw_score{0};
    long long ec_rt_lag_ns{0};
    std::array<double, 6> camera_pose{};
    bool camera_connected{false};
    int speed_pct{20};
    bool rtlog_enable{false};
    size_t rtlog_n{0};
    std::string rtlog_path;
    std::string rtlog_label;
    bool jog_active{false};
    int jog_mode{0};
    double jog_sigma{std::numeric_limits<double>::infinity()};
    bool feedback_ready{false};
    bool motion_ready{false};
    bool e_stop_latched{false};
    uint64_t hmi_notice_seq{0};
    std::string hmi_notice;
};

static UiCmd g_ui_cmd;
static UiStatus g_ui_st;
static std::atomic<bool> g_hmi_motion_enabled{false};
static std::atomic<bool> g_e_stop_latched{false};
static std::atomic<bool> g_feedback_ready{false};
static std::atomic<bool> g_motion_ready{false};
static std::atomic<bool> g_handeye_active{false};
// Latch when idle fault pulses flap repeatedly. Requires clear_fault to release.
static std::atomic<bool> g_idle_fault_hold{false};
static std::atomic<uint64_t> g_idle_fault_hold_until_ms{0};

static std::string JsonEscape(const std::string& s)
{
    std::string out;
    out.reserve(s.size() + 8);
    for (const unsigned char ch : s)
    {
        switch (ch)
        {
        case '\"': out += "\\\""; break;
        case '\\': out += "\\\\"; break;
        case '\n': out += "\\n"; break;
        case '\r': out += "\\r"; break;
        case '\t': out += "\\t"; break;
        default:
            if (ch >= 0x20)
                out.push_back(static_cast<char>(ch));
            break;
        }
    }
    return out;
}

static inline bool RejectIfEstop(httplib::Response& res)
{
    if (g_e_stop_latched.load(std::memory_order_relaxed))
    {
        res.status = 409;
        res.set_content("e_stop_latched\n", "text/plain");
        return true;
    }
    return false;
}

static inline bool RejectIfMotionNotReady(httplib::Response& res)
{
    if (RejectIfEstop(res))
        return true;
    if (!g_motion_ready.load(std::memory_order_relaxed))
    {
        res.status = 409;
        res.set_content("motion_not_ready\n", "text/plain");
        return true;
    }
    return false;
}

static inline bool RejectIfJogNotArmed(httplib::Response& res)
{
    if (RejectIfMotionNotReady(res))
        return true;
    // /api/start is async (request -> main-loop apply). Reject early jog-start
    // until HMI motion is actually armed to avoid start/stop race injections.
    if (!g_hmi_motion_enabled.load(std::memory_order_relaxed))
    {
        res.status = 409;
        res.set_content("motion_not_ready\n", "text/plain");
        return true;
    }
    return false;
}

struct RtJogCommand
{
    std::atomic<int> mode{(int)RtJogMode::None};
    std::atomic<uint64_t> last_update_ms{0};
    std::array<std::atomic<double>, 6> joint_vel_model;
    std::array<std::atomic<double>, 6> cart_twist_base;

    RtJogCommand()
    {
        for (int i = 0; i < 6; ++i)
        {
            joint_vel_model[i].store(0.0, std::memory_order_relaxed);
            cart_twist_base[i].store(0.0, std::memory_order_relaxed);
        }
    }
};

struct RtJogLimits
{
    std::array<std::atomic<double>, 6> joint_vmax_hw;
    std::array<std::atomic<double>, 6> joint_amax_hw;
    std::atomic<double> cart_lin_max_m_s{0.03};
    std::atomic<double> cart_ang_max_rad_s{0.20};

    RtJogLimits()
    {
        for (int i = 0; i < 6; ++i)
        {
            joint_vmax_hw[i].store(0.20, std::memory_order_relaxed);
            joint_amax_hw[i].store(1.00, std::memory_order_relaxed);
        }
    }
};

static RtJogCommand g_rt_jog_cmd;
static RtJogLimits g_rt_jog_limits;
static std::atomic<double> g_rt_jog_sigma{std::numeric_limits<double>::infinity()};
// True while RT is executing jog-release deceleration tail (button released but still ramping to zero).
static std::atomic<bool> g_rt_jog_release_active{false};
// Soft-stop dump is deferred until release tail fully settles, so CSV contains true stop dynamics.
static std::atomic<int> g_rt_jog_dump_pending{0};
static std::atomic<uint64_t> g_rt_jog_sid_floor{1};
static std::atomic<uint64_t> g_rt_jog_sid_active{0};
static std::atomic<int> g_rt_jog_soft_hold_req{0};
static std::atomic<int> g_rt_jog_soft_flush_req{0};
static std::atomic<int> g_rt_jog_hard_stop_req{0};

static std::mutex g_hmi_camera_frame_mtx;
static std::vector<unsigned char> g_hmi_camera_frame_jpeg;
static std::atomic<uint64_t> g_hmi_camera_frame_ts_ms{0};

static void PublishHmiCameraFrame(const cv::Mat& rgb_image)
{
    if (rgb_image.empty())
        return;
    cv::Mat jpeg_input = rgb_image;
    if (rgb_image.channels() == 3)
    {
        // Keep the internal vision pipeline in RGB; convert only for JPEG/OpenCV display conventions.
        cv::cvtColor(rgb_image, jpeg_input, cv::COLOR_RGB2BGR);
    }
    std::vector<unsigned char> jpeg;
    std::vector<int> params{cv::IMWRITE_JPEG_QUALITY, 85};
    if (!cv::imencode(".jpg", jpeg_input, jpeg, params))
        return;
    {
        std::lock_guard<std::mutex> lk(g_hmi_camera_frame_mtx);
        g_hmi_camera_frame_jpeg = std::move(jpeg);
    }
    const uint64_t ts_ms = (uint64_t)std::chrono::duration_cast<std::chrono::milliseconds>(
                               std::chrono::system_clock::now().time_since_epoch())
                               .count();
    g_hmi_camera_frame_ts_ms.store(ts_ms, std::memory_order_relaxed);
    {
        std::lock_guard<std::mutex> lk(g_ui_st.m);
        g_ui_st.camera_connected = true;
    }
}

struct HandEyeDetection
{
    bool ok{false};
    cv::Vec3d rvec{0.0, 0.0, 0.0};
    cv::Vec3d tvec{0.0, 0.0, 0.0};
    double reproj_rmse{std::numeric_limits<double>::quiet_NaN()};
    int marker_count{0};
    int charuco_count{0};
    cv::Mat annotated;
};

struct HandEyeSampleRecord
{
    int sample_idx{-1};
    bool accepted{false};
    uint64_t capture_unix_ms{0};
    std::string image_path;
    std::string depth_path;
    std::string pose_path;
    std::string annotated_path;
    double reproj_rmse{std::numeric_limits<double>::quiet_NaN()};
    double sharpness_lap_var{std::numeric_limits<double>::quiet_NaN()};
    int marker_count{0};
    int charuco_count{0};
    std::string reject_reason;
    Eigen::VectorXd q_hw{Eigen::VectorXd::Zero(6)};
    Eigen::VectorXd q_model{Eigen::VectorXd::Zero(6)};
    Eigen::VectorXd tool_pose{Eigen::VectorXd::Zero(6)};
    Eigen::VectorXd target_pose{Eigen::VectorXd::Zero(6)};
    cv::Vec3d rvec_target_to_cam{0.0, 0.0, 0.0};
    cv::Vec3d tvec_target_to_cam{0.0, 0.0, 0.0};
};

struct HandEyeCalibrationState
{
    enum class Phase
    {
        Idle = 0,
        PlanTarget = 1,
        WaitMotionSettle = 2,
        CaptureSample = 3,
        Finalize = 4,
        Done = 5,
        Failed = 6
    };

    bool active{false};
    bool manual_mode{false};
    bool manual_capture_pending{false};
    bool finalized{false};
    std::string fail_reason;
    std::filesystem::path out_dir;
    std::unique_ptr<LuminWaveD3CRGBD> camera;
    cv::Ptr<cv::aruco::Dictionary> dictionary;
    cv::Ptr<cv::aruco::CharucoBoard> board;
    std::vector<Eigen::VectorXd> targets;
    std::vector<HandEyeSampleRecord> samples;
    std::size_t next_target_idx{0};
    int accepted_samples{0};
    Phase phase{Phase::Idle};
    Eigen::VectorXd q_center_hw{Eigen::VectorXd::Zero(6)};
    Eigen::VectorXd pose_center{Eigen::VectorXd::Zero(6)};
    Eigen::VectorXd active_target_pose{Eigen::VectorXd::Zero(6)};
    Eigen::VectorXd active_target_q_goal_hw{Eigen::VectorXd::Zero(6)};
    Eigen::VectorXd active_start_q_hw{Eigen::VectorXd::Zero(6)};
    int active_target_idx{-1};
    double active_plan_delta_inf{0.0};
    std::array<double, 6> joint_delta_limit_rad{{0.0, 0.0, 0.0, 0.0, 0.0, 0.0}};
    std::vector<int> target_reject_streak;
    std::array<double, 6> tool_to_camera_pose_xyzrpy{{0.0, 0.0, 0.0, 0.0, 0.0, 0.0}};
    int total_capture_attempts{0};
    int capture_retry_same_pose{0};
    int max_capture_attempts{180};
    int max_capture_retry_same_pose{2};
    int max_accepted_samples{60};
    bool require_more_samples_after_quality_fail{false};
    int finalize_quality_retry_count{0};
    int settle_ok_consec{0};
    int capture_invalid_q_consec{0};
    int j5_synth_last_fail_sign{0};
    int speed_pct_before{20};
    bool speed_override_active{false};
    int board_squares_x{5};
    int board_squares_y{7};
    double board_square_size_m{0.047};
    double board_marker_size_m{0.047 * (42.0 / 58.0)};
    std::chrono::steady_clock::time_point phase_deadline{};
};

static constexpr int kHandEyeRequiredSamples = 25;
static constexpr int kHandEyeBoardSquaresXDefault = 5;
static constexpr int kHandEyeBoardSquaresYDefault = 7;
static constexpr double kHandEyeBoardSquareSizeMDefault = 0.047;
static constexpr double kHandEyeBoardMarkerToSquareRatioDefault = 42.0 / 58.0;
static constexpr int kHandEyeCaptureDelaySec = 5;
static constexpr int kSpeedPctHardMin = 5;
static constexpr int kSpeedPctUiMin = 10;
static constexpr int kHandEyeAutoSpeedPct = 5;
static constexpr double kNormalAccScaleFloor = 0.35;
static constexpr double kNormalJerkScaleFloor = 0.30;
static constexpr double kHandEyeAccScaleFloor = 0.15;
static constexpr double kHandEyeJerkScaleFloor = 0.10;
static constexpr double kHandEyeJ5BracketMaxDeltaDeg = 30.0;

struct HandEyeDetectionQualityGate
{
    int min_markers{8};
    int min_charuco{14};
    double max_reproj_rmse_px{2.5};
    double min_sharpness_lap_var{25.0};
};

static const HandEyeDetectionQualityGate& GetHandEyeDetectionQualityGate()
{
    static const HandEyeDetectionQualityGate gate = [] {
        HandEyeDetectionQualityGate g;
        g.min_markers = std::clamp(
            EnvIntOrDefault("HAND_EYE_QUALITY_MIN_MARKERS", g.min_markers), 1, 200);
        g.min_charuco = std::clamp(
            EnvIntOrDefault("HAND_EYE_QUALITY_MIN_CHARUCO", g.min_charuco), 1, 400);
        g.max_reproj_rmse_px = std::clamp(
            EnvDoubleOrDefault("HAND_EYE_QUALITY_MAX_REPROJ_RMSE_PX", g.max_reproj_rmse_px),
            0.05, 20.0);
        g.min_sharpness_lap_var = std::clamp(
            EnvDoubleOrDefault("HAND_EYE_QUALITY_MIN_SHARPNESS_LAP_VAR", g.min_sharpness_lap_var),
            0.0, 1e6);
        return g;
    }();
    return gate;
}

static std::string MakeTimestampedStem(const std::string& base)
{
    using namespace std::chrono;
    const auto now = system_clock::now();
    const auto tt = system_clock::to_time_t(now);
    std::tm tm{};
    localtime_r(&tt, &tm);
    char buf[128];
    std::snprintf(buf, sizeof(buf), "%s_%04d%02d%02d_%02d%02d%02d",
                  base.c_str(),
                  tm.tm_year + 1900, tm.tm_mon + 1, tm.tm_mday,
                  tm.tm_hour, tm.tm_min, tm.tm_sec);
    return std::string(buf);
}

static Eigen::Matrix4d PoseVecToMatrix(const Eigen::VectorXd& pose)
{
    return Pose_To_Rotation_Matrix(RotationRepresentationType::fixed_angle_xyz, pose);
}

static Eigen::VectorXd MatrixToPoseVec(const Eigen::Matrix4d& T)
{
    return Rotation_Matrix_To_Pose(RotationRepresentationType::fixed_angle_xyz, T);
}

struct HandEyeConsistencyMetrics
{
    bool valid{false};
    int accepted_samples{0};
    double translation_rmse_mm{std::numeric_limits<double>::infinity()};
    double rotation_rmse_deg{std::numeric_limits<double>::infinity()};
};

struct HandEyeOutlierRecord
{
    int row_index{-1};
    int sample_idx{-1};
    double translation_err_mm{std::numeric_limits<double>::infinity()};
    double rotation_err_deg{std::numeric_limits<double>::infinity()};
    double severity{std::numeric_limits<double>::infinity()};
    bool outlier{false};
};

struct HandEyeOutlierReport
{
    bool valid{false};
    int total_samples{0};
    int inlier_samples{0};
    int outlier_samples{0};
    double median_t_mm{std::numeric_limits<double>::quiet_NaN()};
    double median_r_deg{std::numeric_limits<double>::quiet_NaN()};
    double mad_t_mm{std::numeric_limits<double>::quiet_NaN()};
    double mad_r_deg{std::numeric_limits<double>::quiet_NaN()};
    double threshold_t_mm{std::numeric_limits<double>::quiet_NaN()};
    double threshold_r_deg{std::numeric_limits<double>::quiet_NaN()};
    std::vector<HandEyeOutlierRecord> records;
};

struct HandEyeRuntimeCandidate
{
    bool found{false};
    bool pass_quality_gate{false};
    std::filesystem::path dataset_dir;
    Eigen::Matrix4d T_tool_to_camera{Eigen::Matrix4d::Identity()};
    Eigen::Matrix4d T_camera_to_tool{Eigen::Matrix4d::Identity()};
    HandEyeConsistencyMetrics metrics;
    std::string reason;
};

static std::vector<std::string> SplitCsvLineSimple(const std::string& line)
{
    std::vector<std::string> fields;
    fields.reserve(64);
    std::string token;
    token.reserve(line.size());
    bool in_quotes = false;
    for (char ch : line)
    {
        if (ch == '"')
        {
            in_quotes = !in_quotes;
            continue;
        }
        if (ch == ',' && !in_quotes)
        {
            fields.push_back(token);
            token.clear();
            continue;
        }
        token.push_back(ch);
    }
    fields.push_back(token);
    return fields;
}

static double MedianOf(std::vector<double> values)
{
    if (values.empty())
        return std::numeric_limits<double>::quiet_NaN();
    const std::size_t n = values.size();
    const std::size_t mid = n / 2;
    std::nth_element(values.begin(), values.begin() + static_cast<std::ptrdiff_t>(mid), values.end());
    double med = values[mid];
    if ((n % 2u) == 0u)
    {
        std::nth_element(values.begin(), values.begin() + static_cast<std::ptrdiff_t>(mid - 1), values.end());
        med = 0.5 * (med + values[mid - 1]);
    }
    return med;
}

static bool ParseDoubleStrict(const std::string& text, double* out)
{
    if (out == nullptr)
        return false;
    const char* start = text.c_str();
    char* end = nullptr;
    const double v = std::strtod(start, &end);
    if (end == start)
        return false;
    while (end && *end != '\0')
    {
        if (!std::isspace(static_cast<unsigned char>(*end)))
            return false;
        ++end;
    }
    *out = v;
    return std::isfinite(v);
}

static bool LoadHandEyeSamplesCsv(const std::filesystem::path& csv_path,
                                  std::vector<HandEyeSampleRecord>* samples_out,
                                  std::string* error)
{
    if (error)
        error->clear();
    if (samples_out == nullptr)
    {
        if (error) *error = "samples_out is null";
        return false;
    }

    std::ifstream ifs(csv_path);
    if (!ifs.is_open())
    {
        if (error) *error = "failed to open csv: " + csv_path.string();
        return false;
    }

    std::string header_line;
    if (!std::getline(ifs, header_line))
    {
        if (error) *error = "empty csv: " + csv_path.string();
        return false;
    }
    const std::vector<std::string> header = SplitCsvLineSimple(header_line);
    std::map<std::string, std::size_t> col;
    for (std::size_t i = 0; i < header.size(); ++i)
        col[header[i]] = i;

    auto has_col = [&](const std::string& name) { return col.find(name) != col.end(); };
    if (!has_col("accepted"))
    {
        if (error) *error = "csv missing accepted column";
        return false;
    }
    for (int i = 0; i < 6; ++i)
    {
        if (!has_col("tool_pose" + std::to_string(i)))
        {
            if (error) *error = "csv missing tool_pose columns";
            return false;
        }
    }
    if (!has_col("rvec0") || !has_col("rvec1") || !has_col("rvec2") ||
        !has_col("tvec0") || !has_col("tvec1") || !has_col("tvec2"))
    {
        if (error) *error = "csv missing rvec/tvec columns";
        return false;
    }

    samples_out->clear();
    std::string line;
    while (std::getline(ifs, line))
    {
        if (line.empty())
            continue;
        std::vector<std::string> fields = SplitCsvLineSimple(line);
        if (fields.size() < header.size())
            fields.resize(header.size());

        HandEyeSampleRecord s;
        s.tool_pose = Eigen::VectorXd::Zero(6);
        s.q_hw = Eigen::VectorXd::Zero(6);
        s.target_pose = Eigen::VectorXd::Zero(6);
        s.accepted = (std::strtol(fields[col["accepted"]].c_str(), nullptr, 10) != 0);

        bool ok = true;
        for (int i = 0; i < 6; ++i)
        {
            const std::string key = "tool_pose" + std::to_string(i);
            double v = 0.0;
            if (!ParseDoubleStrict(fields[col[key]], &v))
            {
                ok = false;
                break;
            }
            s.tool_pose[i] = v;
        }
        double r0 = 0.0, r1 = 0.0, r2 = 0.0, t0 = 0.0, t1 = 0.0, t2 = 0.0;
        ok = ok && ParseDoubleStrict(fields[col["rvec0"]], &r0);
        ok = ok && ParseDoubleStrict(fields[col["rvec1"]], &r1);
        ok = ok && ParseDoubleStrict(fields[col["rvec2"]], &r2);
        ok = ok && ParseDoubleStrict(fields[col["tvec0"]], &t0);
        ok = ok && ParseDoubleStrict(fields[col["tvec1"]], &t1);
        ok = ok && ParseDoubleStrict(fields[col["tvec2"]], &t2);
        if (!ok)
            continue;

        s.rvec_target_to_cam = cv::Vec3d(r0, r1, r2);
        s.tvec_target_to_cam = cv::Vec3d(t0, t1, t2);
        samples_out->push_back(std::move(s));
    }

    if (samples_out->empty())
    {
        if (error) *error = "no parsable samples in csv";
        return false;
    }
    return true;
}

static bool BuildHandEyeTargetInBase(
    const std::vector<HandEyeSampleRecord>& samples,
    const Eigen::Matrix4d& T_camera_to_tool,
    const std::vector<int>* row_indices,
    std::vector<int>* out_rows,
    std::vector<int>* out_sample_indices,
    std::vector<Eigen::Matrix4d>* out_target_in_base)
{
    if (out_rows == nullptr || out_sample_indices == nullptr || out_target_in_base == nullptr)
        return false;
    out_rows->clear();
    out_sample_indices->clear();
    out_target_in_base->clear();

    std::vector<int> rows;
    if (row_indices != nullptr && !row_indices->empty())
    {
        rows = *row_indices;
    }
    else
    {
        rows.reserve(samples.size());
        for (std::size_t i = 0; i < samples.size(); ++i)
            rows.push_back(static_cast<int>(i));
    }

    for (int row : rows)
    {
        if (row < 0 || row >= static_cast<int>(samples.size()))
            continue;
        const auto& s = samples[static_cast<std::size_t>(row)];
        if (!s.accepted)
            continue;
        if (s.tool_pose.size() != 6 || !s.tool_pose.allFinite())
            continue;
        if (!std::isfinite(s.rvec_target_to_cam[0]) || !std::isfinite(s.rvec_target_to_cam[1]) ||
            !std::isfinite(s.rvec_target_to_cam[2]) || !std::isfinite(s.tvec_target_to_cam[0]) ||
            !std::isfinite(s.tvec_target_to_cam[1]) || !std::isfinite(s.tvec_target_to_cam[2]))
            continue;

        cv::Mat Rt;
        cv::Rodrigues(s.rvec_target_to_cam, Rt);
        Eigen::Matrix4d T_target_to_camera = Eigen::Matrix4d::Identity();
        for (int r = 0; r < 3; ++r)
        {
            for (int c = 0; c < 3; ++c)
                T_target_to_camera(r, c) = Rt.at<double>(r, c);
            T_target_to_camera(r, 3) = s.tvec_target_to_cam[r];
        }

        const Eigen::Matrix4d T_gripper_to_base = PoseVecToMatrix(s.tool_pose);
        out_rows->push_back(row);
        out_sample_indices->push_back(s.sample_idx);
        out_target_in_base->push_back(T_gripper_to_base * T_camera_to_tool * T_target_to_camera);
    }
    return true;
}

static HandEyeConsistencyMetrics EvaluateTargetInBaseConsistency(
    const std::vector<Eigen::Matrix4d>& target_in_base)
{
    HandEyeConsistencyMetrics metrics;
    metrics.accepted_samples = static_cast<int>(target_in_base.size());
    if (target_in_base.size() < 3)
        return metrics;

    Eigen::Vector3d p_mean = Eigen::Vector3d::Zero();
    for (const auto& T : target_in_base)
        p_mean += T.block<3, 1>(0, 3);
    p_mean /= static_cast<double>(target_in_base.size());

    double trans_sq_sum = 0.0;
    for (const auto& T : target_in_base)
    {
        const double d = (T.block<3, 1>(0, 3) - p_mean).norm();
        trans_sq_sum += d * d;
    }
    metrics.translation_rmse_mm =
        std::sqrt(trans_sq_sum / static_cast<double>(target_in_base.size())) * 1000.0;

    const Eigen::Matrix3d R_ref = target_in_base.front().block<3, 3>(0, 0);
    double rot_sq_sum = 0.0;
    for (const auto& T : target_in_base)
    {
        const Eigen::Matrix3d R_rel = R_ref.transpose() * T.block<3, 3>(0, 0);
        const double cos_theta = std::clamp((R_rel.trace() - 1.0) * 0.5, -1.0, 1.0);
        const double theta = std::acos(cos_theta);
        rot_sq_sum += theta * theta;
    }
    metrics.rotation_rmse_deg =
        std::sqrt(rot_sq_sum / static_cast<double>(target_in_base.size())) * (180.0 / M_PI);
    metrics.valid = std::isfinite(metrics.translation_rmse_mm) &&
                    std::isfinite(metrics.rotation_rmse_deg);
    return metrics;
}

static HandEyeOutlierReport AnalyzeHandEyeOutliers(
    const std::vector<int>& row_indices,
    const std::vector<int>& sample_indices,
    const std::vector<Eigen::Matrix4d>& target_in_base)
{
    HandEyeOutlierReport report;
    const std::size_t n = target_in_base.size();
    if (row_indices.size() != n || sample_indices.size() != n || n < 3)
        return report;

    std::vector<double> xs;
    std::vector<double> ys;
    std::vector<double> zs;
    xs.reserve(n);
    ys.reserve(n);
    zs.reserve(n);
    for (const auto& T : target_in_base)
    {
        xs.push_back(T(0, 3));
        ys.push_back(T(1, 3));
        zs.push_back(T(2, 3));
    }
    const Eigen::Vector3d p_med(MedianOf(xs), MedianOf(ys), MedianOf(zs));

    std::size_t ref_idx = 0;
    double best_dist = std::numeric_limits<double>::infinity();
    for (std::size_t i = 0; i < n; ++i)
    {
        const double d = (target_in_base[i].block<3, 1>(0, 3) - p_med).norm();
        if (d < best_dist)
        {
            best_dist = d;
            ref_idx = i;
        }
    }
    const Eigen::Matrix3d R_ref = target_in_base[ref_idx].block<3, 3>(0, 0);

    std::vector<double> terrs_mm;
    std::vector<double> rerrs_deg;
    terrs_mm.reserve(n);
    rerrs_deg.reserve(n);
    report.records.reserve(n);
    for (std::size_t i = 0; i < n; ++i)
    {
        const Eigen::Vector3d p = target_in_base[i].block<3, 1>(0, 3);
        const double terr_mm = (p - p_med).norm() * 1000.0;
        const Eigen::Matrix3d R_rel = R_ref.transpose() * target_in_base[i].block<3, 3>(0, 0);
        const double c = std::clamp((R_rel.trace() - 1.0) * 0.5, -1.0, 1.0);
        const double rerr_deg = std::acos(c) * (180.0 / M_PI);
        terrs_mm.push_back(terr_mm);
        rerrs_deg.push_back(rerr_deg);
        HandEyeOutlierRecord rec;
        rec.row_index = row_indices[i];
        rec.sample_idx = sample_indices[i];
        rec.translation_err_mm = terr_mm;
        rec.rotation_err_deg = rerr_deg;
        report.records.push_back(rec);
    }

    report.median_t_mm = MedianOf(terrs_mm);
    report.median_r_deg = MedianOf(rerrs_deg);
    std::vector<double> tdev;
    std::vector<double> rdev;
    tdev.reserve(n);
    rdev.reserve(n);
    for (std::size_t i = 0; i < n; ++i)
    {
        tdev.push_back(std::abs(terrs_mm[i] - report.median_t_mm));
        rdev.push_back(std::abs(rerrs_deg[i] - report.median_r_deg));
    }
    report.mad_t_mm = MedianOf(tdev);
    report.mad_r_deg = MedianOf(rdev);

    const double mad_k = std::clamp(
        EnvDoubleOrDefault("HAND_EYE_OUTLIER_MAD_K", 3.0), 1.0, 10.0);
    const double min_t_mm = std::clamp(
        EnvDoubleOrDefault("HAND_EYE_OUTLIER_MIN_T_MM", 12.0), 0.5, 500.0);
    const double min_r_deg = std::clamp(
        EnvDoubleOrDefault("HAND_EYE_OUTLIER_MIN_R_DEG", 1.2), 0.05, 60.0);
    const double hard_t_mm = std::clamp(
        EnvDoubleOrDefault("HAND_EYE_OUTLIER_HARD_T_MM", 80.0), 1.0, 2000.0);
    const double hard_r_deg = std::clamp(
        EnvDoubleOrDefault("HAND_EYE_OUTLIER_HARD_R_DEG", 6.0), 0.1, 180.0);

    const double sigma_t = std::max(1e-9, 1.4826 * report.mad_t_mm);
    const double sigma_r = std::max(1e-9, 1.4826 * report.mad_r_deg);
    report.threshold_t_mm = std::max(min_t_mm, report.median_t_mm + mad_k * sigma_t);
    report.threshold_r_deg = std::max(min_r_deg, report.median_r_deg + mad_k * sigma_r);

    int inliers = 0;
    int outliers = 0;
    for (auto& rec : report.records)
    {
        const bool outlier =
            rec.translation_err_mm > report.threshold_t_mm ||
            rec.rotation_err_deg > report.threshold_r_deg ||
            rec.translation_err_mm > hard_t_mm ||
            rec.rotation_err_deg > hard_r_deg;
        rec.outlier = outlier;
        rec.severity = std::max(
            rec.translation_err_mm / std::max(1e-9, report.threshold_t_mm),
            rec.rotation_err_deg / std::max(1e-9, report.threshold_r_deg));
        if (outlier)
            ++outliers;
        else
            ++inliers;
    }
    std::sort(report.records.begin(), report.records.end(),
              [](const HandEyeOutlierRecord& a, const HandEyeOutlierRecord& b) {
                  if (a.outlier != b.outlier)
                      return a.outlier > b.outlier;
                  return a.severity > b.severity;
              });
    report.total_samples = static_cast<int>(n);
    report.inlier_samples = inliers;
    report.outlier_samples = outliers;
    report.valid = true;
    return report;
}

static HandEyeConsistencyMetrics EvaluateHandEyeConsistency(
    const std::vector<HandEyeSampleRecord>& samples,
    const Eigen::Matrix4d& T_camera_to_tool)
{
    std::vector<int> rows;
    std::vector<int> sample_indices;
    std::vector<Eigen::Matrix4d> target_in_base;
    BuildHandEyeTargetInBase(samples, T_camera_to_tool, nullptr, &rows, &sample_indices, &target_in_base);
    return EvaluateTargetInBaseConsistency(target_in_base);
}

static bool LoadToolToCameraFromYaml(const std::filesystem::path& result_yml,
                                     Eigen::Matrix4d* T_tool_to_camera,
                                     std::string* error)
{
    if (error)
        error->clear();
    if (T_tool_to_camera == nullptr)
    {
        if (error) *error = "T_tool_to_camera is null";
        return false;
    }

    cv::FileStorage fs(result_yml.string(), cv::FileStorage::READ);
    if (!fs.isOpened())
    {
        if (error) *error = "failed to open yml: " + result_yml.string();
        return false;
    }
    cv::FileNode n = fs["T_tool_to_camera"];
    if (n.empty() || !n.isSeq() || n.size() != 16)
    {
        if (error) *error = "invalid T_tool_to_camera in yml";
        return false;
    }
    Eigen::Matrix4d T = Eigen::Matrix4d::Identity();
    for (int i = 0; i < 16; ++i)
    {
        const double v = n[i].real();
        if (!std::isfinite(v))
        {
            if (error) *error = "non-finite value in T_tool_to_camera";
            return false;
        }
        T(i / 4, i % 4) = v;
    }
    *T_tool_to_camera = T;
    return true;
}

static HandEyeRuntimeCandidate LoadLatestHandEyeCandidate(
    const std::filesystem::path& data_root,
    double max_translation_rmse_mm,
    double max_rotation_rmse_deg)
{
    HandEyeRuntimeCandidate out;
    std::error_code ec;
    std::filesystem::path root = data_root;
    if ((!std::filesystem::exists(root, ec) || !std::filesystem::is_directory(root, ec)) &&
        root.is_relative())
    {
        const std::filesystem::path alt = std::filesystem::path("..") / root;
        if (std::filesystem::exists(alt, ec) && std::filesystem::is_directory(alt, ec))
            root = alt;
    }
    if (!std::filesystem::exists(root, ec) || !std::filesystem::is_directory(root, ec))
    {
        out.reason = "data root not found: " + data_root.string();
        return out;
    }

    std::filesystem::path best_dir;
    std::filesystem::file_time_type best_time{};
    bool have_dir = false;
    for (const auto& entry : std::filesystem::directory_iterator(root, ec))
    {
        if (ec)
            break;
        if (!entry.is_directory())
            continue;
        const auto result_yml = entry.path() / "handeye_result.yml";
        const auto samples_csv = entry.path() / "samples.csv";
        if (!std::filesystem::exists(result_yml) || !std::filesystem::exists(samples_csv))
            continue;
        const auto t = std::filesystem::last_write_time(result_yml, ec);
        if (ec)
            continue;
        if (!have_dir || t > best_time)
        {
            best_time = t;
            best_dir = entry.path();
            have_dir = true;
        }
    }

    if (!have_dir)
    {
        out.reason = "no dataset has handeye_result.yml + samples.csv";
        return out;
    }

    out.found = true;
    out.dataset_dir = best_dir;
    const auto result_yml = best_dir / "handeye_result.yml";
    const auto samples_csv = best_dir / "samples.csv";

    std::string err;
    if (!LoadToolToCameraFromYaml(result_yml, &out.T_tool_to_camera, &err))
    {
        out.reason = err;
        return out;
    }
    out.T_camera_to_tool = out.T_tool_to_camera.inverse();

    std::vector<HandEyeSampleRecord> samples;
    if (!LoadHandEyeSamplesCsv(samples_csv, &samples, &err))
    {
        out.reason = err;
        return out;
    }

    out.metrics = EvaluateHandEyeConsistency(samples, out.T_camera_to_tool);
    if (!out.metrics.valid)
    {
        out.reason = "consistency metric invalid";
        return out;
    }
    out.pass_quality_gate =
        out.metrics.accepted_samples >= kHandEyeRequiredSamples &&
        out.metrics.translation_rmse_mm <= max_translation_rmse_mm &&
        out.metrics.rotation_rmse_deg <= max_rotation_rmse_deg;
    return out;
}

static bool WriteHandEyePoseSnapshot(const std::filesystem::path& pose_path,
                                     const Eigen::VectorXd& q_hw,
                                     const Eigen::VectorXd& tool_pose)
{
    if (q_hw.size() != 6 || tool_pose.size() != 6 || !q_hw.allFinite() || !tool_pose.allFinite())
        return false;

    std::ofstream ofs(pose_path);
    if (!ofs.is_open())
        return false;

    constexpr double kRadToDeg = 180.0 / 3.14159265358979323846;
    const double x_mm = tool_pose[0] * 1000.0;
    const double y_mm = tool_pose[1] * 1000.0;
    const double z_mm = tool_pose[2] * 1000.0;
    const double w_deg = tool_pose[3] * kRadToDeg;
    const double p_deg = tool_pose[4] * kRadToDeg;
    const double r_deg = tool_pose[5] * kRadToDeg;

    ofs.setf(std::ios::fixed);
    ofs.precision(9);
    ofs << "x_m,y_m,z_m,rx_rad,ry_rad,rz_rad,x_mm,y_mm,z_mm,w_deg,p_deg,r_deg,q1_rad,q2_rad,q3_rad,q4_rad,q5_rad,q6_rad\n";
    ofs << tool_pose[0] << "," << tool_pose[1] << "," << tool_pose[2] << ","
        << tool_pose[3] << "," << tool_pose[4] << "," << tool_pose[5] << ","
        << x_mm << "," << y_mm << "," << z_mm << ","
        << w_deg << "," << p_deg << "," << r_deg;
    for (int i = 0; i < 6; ++i)
        ofs << "," << q_hw[i];
    ofs << "\n";
    return true;
}

static std::vector<Eigen::VectorXd> BuildHandEyeSamplingTargets(const Eigen::VectorXd& center_pose,
                                                                double board_width_m,
                                                                double board_height_m)
{
    std::vector<Eigen::VectorXd> targets;
    if (center_pose.size() != 6 || !center_pose.allFinite())
        return targets;

    const Eigen::Matrix4d T_center = PoseVecToMatrix(center_pose);
    const double safe_board_width_m = std::clamp(board_width_m, 0.10, 0.80);
    const double safe_board_height_m = std::clamp(board_height_m, 0.10, 0.80);
    const double board_short_m = std::min(safe_board_width_m, safe_board_height_m);

    // Relative motion profile around current TCP pose.
    const double span_xy_m = std::clamp(board_short_m * 0.25, 0.015, 0.045);
    const double span_z_m = std::clamp(board_short_m * 0.15, 0.010, 0.030);
    constexpr double kDegToRad = 3.14159265358979323846 / 180.0;
    const double rot_small_rad = 6.0 * kDegToRad;
    const double rot_mid_rad = 10.0 * kDegToRad;
    const double yaw_span_rad = 24.0 * kDegToRad;
    const double yaw_extreme_rad = std::clamp(kHandEyeJ5BracketMaxDeltaDeg * kDegToRad,
                                              yaw_span_rad,
                                              35.0 * kDegToRad);

    struct RelativeShot
    {
        double dx;
        double dy;
        double dz;
        double rx;
        double ry;
        double rz;
    };

    // All offsets are expressed in current tool frame and composed as T_center * T_offset.
    const std::vector<RelativeShot> relative_shots{
        {0.0, 0.0, 0.0, 0.0, 0.0, 0.0},
        {+span_xy_m, 0.0, 0.0, 0.0, 0.0, 0.0},
        {-span_xy_m, 0.0, 0.0, 0.0, 0.0, 0.0},
        {0.0, +span_xy_m, 0.0, 0.0, 0.0, 0.0},
        {0.0, -span_xy_m, 0.0, 0.0, 0.0, 0.0},
        {+0.70 * span_xy_m, +0.70 * span_xy_m, 0.0, 0.0, 0.0, 0.0},
        {+0.70 * span_xy_m, -0.70 * span_xy_m, 0.0, 0.0, 0.0, 0.0},
        {-0.70 * span_xy_m, +0.70 * span_xy_m, 0.0, 0.0, 0.0, 0.0},
        {-0.70 * span_xy_m, -0.70 * span_xy_m, 0.0, 0.0, 0.0, 0.0},
        {0.0, 0.0, +span_z_m, 0.0, 0.0, 0.0},
        {0.0, 0.0, -span_z_m, 0.0, 0.0, 0.0},
        {+0.85 * span_xy_m, 0.0, +0.60 * span_z_m, 0.0, 0.0, 0.0},
        {-0.85 * span_xy_m, 0.0, +0.60 * span_z_m, 0.0, 0.0, 0.0},
        {0.0, +0.85 * span_xy_m, -0.60 * span_z_m, 0.0, 0.0, 0.0},
        {0.0, -0.85 * span_xy_m, -0.60 * span_z_m, 0.0, 0.0, 0.0},
        {0.0, 0.0, 0.0, +rot_small_rad, 0.0, 0.0},
        {0.0, 0.0, 0.0, -rot_small_rad, 0.0, 0.0},
        {0.0, 0.0, 0.0, 0.0, +rot_small_rad, 0.0},
        {0.0, 0.0, 0.0, 0.0, -rot_small_rad, 0.0},
        {0.0, 0.0, 0.0, 0.0, 0.0, +yaw_span_rad},
        {0.0, 0.0, 0.0, 0.0, 0.0, -yaw_span_rad},
        {0.0, 0.0, 0.0, 0.0, 0.0, +yaw_extreme_rad},
        {0.0, 0.0, 0.0, 0.0, 0.0, -yaw_extreme_rad},
        {+0.25 * span_xy_m, 0.0, +0.25 * span_z_m, 0.0, 0.0, +yaw_extreme_rad},
        {-0.25 * span_xy_m, 0.0, +0.25 * span_z_m, 0.0, 0.0, -yaw_extreme_rad},
        {+0.60 * span_xy_m, 0.0, 0.0, +rot_mid_rad, 0.0, +0.50 * yaw_span_rad},
        {-0.60 * span_xy_m, 0.0, 0.0, -rot_mid_rad, 0.0, -0.50 * yaw_span_rad},
        {0.0, +0.60 * span_xy_m, 0.0, 0.0, +rot_mid_rad, -0.50 * yaw_span_rad},
        {0.0, -0.60 * span_xy_m, 0.0, 0.0, -rot_mid_rad, +0.50 * yaw_span_rad},
        {+0.55 * span_xy_m, +0.55 * span_xy_m, +0.50 * span_z_m, +rot_small_rad, -rot_small_rad, +0.35 * yaw_span_rad},
        {+0.55 * span_xy_m, -0.55 * span_xy_m, -0.50 * span_z_m, -rot_small_rad, +rot_small_rad, -0.35 * yaw_span_rad},
        {-0.55 * span_xy_m, +0.55 * span_xy_m, -0.50 * span_z_m, +rot_small_rad, +rot_small_rad, -0.35 * yaw_span_rad},
        {-0.55 * span_xy_m, -0.55 * span_xy_m, +0.50 * span_z_m, -rot_small_rad, -rot_small_rad, +0.35 * yaw_span_rad},
    };

    targets.reserve(relative_shots.size());
    for (const auto& shot : relative_shots)
    {
        Eigen::Matrix4d T_offset = Eigen::Matrix4d::Identity();
        const Eigen::Matrix3d R_offset =
            (Eigen::AngleAxisd(shot.rz, Eigen::Vector3d::UnitZ()) *
             Eigen::AngleAxisd(shot.ry, Eigen::Vector3d::UnitY()) *
             Eigen::AngleAxisd(shot.rx, Eigen::Vector3d::UnitX()))
                .toRotationMatrix();
        T_offset.block<3, 3>(0, 0) = R_offset;
        T_offset(0, 3) = shot.dx;
        T_offset(1, 3) = shot.dy;
        T_offset(2, 3) = shot.dz;
        const Eigen::VectorXd pose_target = MatrixToPoseVec(T_center * T_offset);
        if (pose_target.size() == 6 && pose_target.allFinite())
            targets.push_back(pose_target);
    }

    if (targets.empty())
    {
        targets.push_back(center_pose);
    }
    else if ((targets.front() - center_pose).norm() > 1e-9)
    {
        targets.insert(targets.begin(), center_pose);
    }

    // Reorder to keep consecutive targets near each other (translation + attitude),
    // which reduces per-step joint jumps and skip probability in case400.
    if (targets.size() > 2)
    {
        std::vector<Eigen::VectorXd> ordered;
        ordered.reserve(targets.size());
        std::vector<unsigned char> used(targets.size(), 0);
        ordered.push_back(targets.front());
        used[0] = 1;

        while (ordered.size() < targets.size())
        {
            const Eigen::VectorXd& prev = ordered.back();
            std::size_t best_idx = 0;
            double best_score = std::numeric_limits<double>::infinity();
            bool found = false;
            for (std::size_t i = 1; i < targets.size(); ++i)
            {
                if (used[i]) continue;
                const Eigen::VectorXd& cand = targets[i];
                const double trans = (cand.head<3>() - prev.head<3>()).norm();
                const double rot = (cand.tail<3>() - prev.tail<3>()).norm();
                const double score = trans + 0.20 * rot;
                if (score < best_score)
                {
                    best_score = score;
                    best_idx = i;
                    found = true;
                }
            }
            if (!found)
                break;
            used[best_idx] = 1;
            ordered.push_back(targets[best_idx]);
        }

        if (ordered.size() == targets.size())
            targets.swap(ordered);
    }

    const int target_cap = std::clamp(
        EnvIntOrDefault("HAND_EYE_TARGETS_MAX", std::max(kHandEyeRequiredSamples * 2, 60)),
        kHandEyeRequiredSamples,
        240);
    if (static_cast<int>(targets.size()) > target_cap)
        targets.resize(static_cast<std::size_t>(target_cap));

    std::cout << "[main:case 400] relative_targets"
              << " board_mm=(" << (safe_board_width_m * 1000.0)
              << "," << (safe_board_height_m * 1000.0) << ")"
              << " span_xy_mm=" << (span_xy_m * 1000.0)
              << " span_z_mm=" << (span_z_m * 1000.0)
              << " rot_small_deg=" << (rot_small_rad * 180.0 / 3.14159265358979323846)
              << " rot_mid_deg=" << (rot_mid_rad * 180.0 / 3.14159265358979323846)
              << " yaw_span_deg=" << (yaw_span_rad * 180.0 / 3.14159265358979323846)
              << " yaw_extreme_deg=" << (yaw_extreme_rad * 180.0 / 3.14159265358979323846)
              << " targets=" << targets.size() << "\n";
    return targets;
}

static bool WriteHandEyeManifestCsv(const HandEyeCalibrationState& calib,
                                    std::string* error,
                                    int min_required_samples = 8)
{
    if (error)
        error->clear();
    if (calib.out_dir.empty())
    {
        if (error) *error = "output dir is empty";
        return false;
    }

    const std::filesystem::path manifest_path = calib.out_dir / "manifest.csv";
    std::ofstream ofs(manifest_path);
    if (!ofs.is_open())
    {
        if (error) *error = "failed to write manifest.csv";
        return false;
    }
    ofs.setf(std::ios::fixed);
    ofs.precision(6);
    ofs << "sample_id,enabled,rgb_path,pose_photo_path,x_mm,y_mm,z_mm,w_deg,p_deg,r_deg,note\n";

    constexpr double kRadToDeg = 180.0 / 3.14159265358979323846;
    int valid_rows = 0;
    for (const auto& s : calib.samples)
    {
        if (!s.accepted || s.image_path.empty())
            continue;
        const std::filesystem::path rgb_abs = std::filesystem::absolute(calib.out_dir / s.image_path);
        const std::string pose_abs = s.pose_path.empty()
                                         ? std::string{}
                                         : std::filesystem::absolute(calib.out_dir / s.pose_path).string();
        const double x_mm = s.tool_pose[0] * 1000.0;
        const double y_mm = s.tool_pose[1] * 1000.0;
        const double z_mm = s.tool_pose[2] * 1000.0;
        const double w_deg = s.tool_pose[3] * kRadToDeg;
        const double p_deg = s.tool_pose[4] * kRadToDeg;
        const double r_deg = s.tool_pose[5] * kRadToDeg;
        ofs << std::setw(3) << std::setfill('0') << std::max(0, s.sample_idx)
            << ",1,"
            << rgb_abs.string() << "," << pose_abs << ","
            << x_mm << "," << y_mm << "," << z_mm << ","
            << w_deg << "," << p_deg << "," << r_deg << ","
            << (calib.manual_mode ? "case400_manual_capture" : "case400_auto_capture") << "\n";
        ++valid_rows;
    }

    if (min_required_samples > 0 && valid_rows < min_required_samples)
    {
        if (error) *error = "valid captured samples < " + std::to_string(min_required_samples);
        return false;
    }

    std::ofstream summary(calib.out_dir / "dataset_summary.txt");
    if (summary.is_open())
    {
        const auto& quality_gate = GetHandEyeDetectionQualityGate();
        summary << "samples=" << valid_rows << "\n";
        summary << "board=Charuco "
                << calib.board_squares_x << "x" << calib.board_squares_y << "\n";
        summary << "square_size_mm=" << (calib.board_square_size_m * 1000.0) << "\n";
        summary << "marker_size_mm=" << (calib.board_marker_size_m * 1000.0) << "\n";
        summary << "quality_min_markers=" << quality_gate.min_markers << "\n";
        summary << "quality_min_charuco=" << quality_gate.min_charuco << "\n";
        summary << "quality_max_reproj_rmse_px=" << quality_gate.max_reproj_rmse_px << "\n";
        summary << "quality_min_sharpness_lap_var=" << quality_gate.min_sharpness_lap_var << "\n";
        summary << "note=run handeye_calibration/scripts on this manifest.csv\n";
    }

    return true;
}

static void SaveHandEyeBoardTemplate(const std::filesystem::path& out_dir,
                                     const cv::Ptr<cv::aruco::CharucoBoard>& board)
{
    if (!board)
        return;
    std::error_code ec;
    std::filesystem::create_directories(out_dir, ec);
    cv::Mat board_image;
    // Generate a board preview without assuming A3/A4 paper constraints.
    const cv::Size chess = board->getChessboardSize();
    const double ratio = (chess.height > 0)
                             ? static_cast<double>(std::max(1, chess.width)) /
                                   static_cast<double>(std::max(1, chess.height))
                             : 1.0;
    const int long_edge_px = 3200;
    int w = 0;
    int h = 0;
    if (ratio >= 1.0)
    {
        w = long_edge_px;
        h = static_cast<int>(std::round(static_cast<double>(long_edge_px) / ratio));
    }
    else
    {
        h = long_edge_px;
        w = static_cast<int>(std::round(static_cast<double>(long_edge_px) * ratio));
    }
    w = std::max(1200, w);
    h = std::max(1200, h);
    board->draw(cv::Size(w, h), board_image, 40, 1);
    cv::imwrite((out_dir / "charuco_board.png").string(), board_image);
}

static double ComputeCharucoReprojectionRmse(const cv::Ptr<cv::aruco::CharucoBoard>& board,
                                             const cv::Mat& charuco_corners,
                                             const cv::Mat& charuco_ids,
                                             const cv::Vec3d& rvec,
                                             const cv::Vec3d& tvec,
                                             const cv::Mat& camera_matrix,
                                             const cv::Mat& dist_coeffs)
{
    if (!board || charuco_corners.empty() || charuco_ids.empty())
        return std::numeric_limits<double>::quiet_NaN();

    std::vector<cv::Point3f> object_points;
    std::vector<cv::Point2f> image_points;
    object_points.reserve(static_cast<std::size_t>(charuco_ids.rows));
    image_points.reserve(static_cast<std::size_t>(charuco_ids.rows));
    for (int i = 0; i < charuco_ids.rows; ++i)
    {
        const int id = charuco_ids.at<int>(i);
        if (id < 0 || id >= static_cast<int>(board->chessboardCorners.size()))
            continue;
        object_points.push_back(board->chessboardCorners[static_cast<std::size_t>(id)]);
        image_points.push_back(charuco_corners.at<cv::Point2f>(i));
    }
    if (object_points.size() < 4)
        return std::numeric_limits<double>::quiet_NaN();

    std::vector<cv::Point2f> projected;
    cv::projectPoints(object_points, rvec, tvec, camera_matrix, dist_coeffs, projected);
    double err2 = 0.0;
    for (std::size_t i = 0; i < projected.size(); ++i)
    {
        const cv::Point2f d = projected[i] - image_points[i];
        err2 += static_cast<double>(d.dot(d));
    }
    return std::sqrt(err2 / static_cast<double>(projected.size()));
}

static HandEyeDetection DetectHandEyeBoardWithGray(const cv::Mat& rgb,
                                                   const cv::Mat& gray,
                                                   const cv::Mat& camera_matrix,
                                                   const cv::Mat& dist_coeffs,
                                                   const cv::Ptr<cv::aruco::Dictionary>& dict,
                                                   const cv::Ptr<cv::aruco::CharucoBoard>& board)
{
    HandEyeDetection out;
    if (rgb.empty() || gray.empty() || !dict || !board)
        return out;

    auto detector_params = cv::aruco::DetectorParameters::create();
    std::vector<int> ids;
    std::vector<std::vector<cv::Point2f>> corners;
    std::vector<std::vector<cv::Point2f>> rejected;
    cv::aruco::detectMarkers(gray, dict, corners, ids, detector_params, rejected);

    out.annotated = rgb.clone();
    out.marker_count = static_cast<int>(ids.size());
    if (ids.empty())
        return out;

    cv::aruco::drawDetectedMarkers(out.annotated, corners, ids);
    cv::aruco::refineDetectedMarkers(gray, board, corners, ids, rejected, camera_matrix, dist_coeffs);

    cv::Mat charuco_corners;
    cv::Mat charuco_ids;
    cv::aruco::interpolateCornersCharuco(corners, ids, gray, board, charuco_corners, charuco_ids, camera_matrix, dist_coeffs);
    out.charuco_count = charuco_ids.rows;
    if (charuco_ids.rows < 6)
        return out;

    cv::aruco::drawDetectedCornersCharuco(out.annotated, charuco_corners, charuco_ids);
    if (!cv::aruco::estimatePoseCharucoBoard(charuco_corners, charuco_ids, board, camera_matrix, dist_coeffs,
                                             out.rvec, out.tvec))
        return out;

    cv::drawFrameAxes(out.annotated, camera_matrix, dist_coeffs, out.rvec, out.tvec, 0.05f);
    out.reproj_rmse = ComputeCharucoReprojectionRmse(board, charuco_corners, charuco_ids,
                                                     out.rvec, out.tvec, camera_matrix, dist_coeffs);
    out.ok = true;
    return out;
}

static bool PreferHandEyeDetection(const HandEyeDetection& a,
                                   const HandEyeDetection& b)
{
    if (a.ok != b.ok)
        return a.ok;
    if (a.charuco_count != b.charuco_count)
        return a.charuco_count > b.charuco_count;
    if (a.marker_count != b.marker_count)
        return a.marker_count > b.marker_count;

    const bool a_rmse_ok = std::isfinite(a.reproj_rmse);
    const bool b_rmse_ok = std::isfinite(b.reproj_rmse);
    if (a_rmse_ok != b_rmse_ok)
        return a_rmse_ok;
    if (a_rmse_ok && b_rmse_ok && std::abs(a.reproj_rmse - b.reproj_rmse) > 1e-12)
        return a.reproj_rmse < b.reproj_rmse;
    return false;
}

static HandEyeDetection DetectHandEyeBoard(const cv::Mat& rgb,
                                           const LuminWaveD3CRGBD::Intrinsics& intr,
                                           const cv::Ptr<cv::aruco::Dictionary>& dict,
                                           const cv::Ptr<cv::aruco::CharucoBoard>& board)
{
    HandEyeDetection out;
    if (rgb.empty() || !intr.valid || !dict || !board)
        return out;

    const cv::Mat camera_matrix = (cv::Mat_<double>(3, 3) << intr.fx, 0.0, intr.cx,
                                                             0.0, intr.fy, intr.cy,
                                                             0.0, 0.0, 1.0);
    const cv::Mat dist_coeffs = (cv::Mat_<double>(1, 5) << intr.k1, intr.k2, intr.p1, intr.p2, intr.k3);
    if (rgb.channels() != 3)
    {
        return DetectHandEyeBoardWithGray(rgb, rgb, camera_matrix, dist_coeffs, dict, board);
    }

    cv::Mat gray_rgb;
    cv::Mat gray_bgr;
    cv::cvtColor(rgb, gray_rgb, cv::COLOR_RGB2GRAY);
    cv::cvtColor(rgb, gray_bgr, cv::COLOR_BGR2GRAY);
    const HandEyeDetection det_rgb =
        DetectHandEyeBoardWithGray(rgb, gray_rgb, camera_matrix, dist_coeffs, dict, board);
    const HandEyeDetection det_bgr =
        DetectHandEyeBoardWithGray(rgb, gray_bgr, camera_matrix, dist_coeffs, dict, board);
    return PreferHandEyeDetection(det_rgb, det_bgr) ? det_rgb : det_bgr;
}

static double ComputeLaplacianVarianceFromGray(const cv::Mat& gray)
{
    if (gray.empty())
        return std::numeric_limits<double>::quiet_NaN();
    cv::Mat lap;
    cv::Laplacian(gray, lap, CV_64F);
    cv::Scalar mean;
    cv::Scalar stddev;
    cv::meanStdDev(lap, mean, stddev);
    const double var = stddev[0] * stddev[0];
    return (std::isfinite(var) ? var : std::numeric_limits<double>::quiet_NaN());
}

static double ComputeImageLaplacianVariance(const cv::Mat& rgb)
{
    if (rgb.empty())
        return std::numeric_limits<double>::quiet_NaN();
    if (rgb.channels() != 3)
        return ComputeLaplacianVarianceFromGray(rgb);

    cv::Mat gray_rgb;
    cv::Mat gray_bgr;
    cv::cvtColor(rgb, gray_rgb, cv::COLOR_RGB2GRAY);
    cv::cvtColor(rgb, gray_bgr, cv::COLOR_BGR2GRAY);
    const double var_rgb = ComputeLaplacianVarianceFromGray(gray_rgb);
    const double var_bgr = ComputeLaplacianVarianceFromGray(gray_bgr);
    if (std::isfinite(var_rgb) && std::isfinite(var_bgr))
        return std::max(var_rgb, var_bgr);
    if (std::isfinite(var_rgb))
        return var_rgb;
    if (std::isfinite(var_bgr))
        return var_bgr;
    return std::numeric_limits<double>::quiet_NaN();
}

enum class HandEyeCaptureInputColorOrder
{
    RGB = 0,
    BGR = 1,
};

static HandEyeCaptureInputColorOrder GetHandEyeCaptureInputColorOrder()
{
    std::string order = "RGB";
    if (const char* v = std::getenv("HAND_EYE_CAPTURE_INPUT_COLOR_ORDER"); v && v[0] != '\0')
        order = v;
    std::transform(order.begin(), order.end(), order.begin(),
                   [](unsigned char ch) { return static_cast<char>(std::toupper(ch)); });
    if (order == "BGR")
        return HandEyeCaptureInputColorOrder::BGR;
    return HandEyeCaptureInputColorOrder::RGB;
}

static const char* HandEyeCaptureInputColorOrderName(HandEyeCaptureInputColorOrder order)
{
    return (order == HandEyeCaptureInputColorOrder::BGR) ? "BGR" : "RGB";
}

static bool CheckHandEyeDetectionQuality(const HandEyeDetection& det,
                                         double sharpness_lap_var,
                                         std::string* reason)
{
    if (reason)
        reason->clear();
    const auto& gate = GetHandEyeDetectionQualityGate();
    if (!det.ok)
    {
        if (reason) *reason = "board pose solve failed";
        return false;
    }
    if (det.marker_count < gate.min_markers)
    {
        if (reason)
        {
            std::ostringstream oss;
            oss << "marker_count too low: " << det.marker_count
                << " < " << gate.min_markers;
            *reason = oss.str();
        }
        return false;
    }
    if (det.charuco_count < gate.min_charuco)
    {
        if (reason)
        {
            std::ostringstream oss;
            oss << "charuco_count too low: " << det.charuco_count
                << " < " << gate.min_charuco;
            *reason = oss.str();
        }
        return false;
    }
    if (!std::isfinite(det.reproj_rmse))
    {
        if (reason) *reason = "reproj_rmse invalid";
        return false;
    }
    if (det.reproj_rmse > gate.max_reproj_rmse_px)
    {
        if (reason)
        {
            std::ostringstream oss;
            oss << "reproj_rmse too high: " << det.reproj_rmse
                << " > " << gate.max_reproj_rmse_px;
            *reason = oss.str();
        }
        return false;
    }
    if (!std::isfinite(sharpness_lap_var))
    {
        if (reason) *reason = "sharpness invalid";
        return false;
    }
    if (sharpness_lap_var < gate.min_sharpness_lap_var)
    {
        if (reason)
        {
            std::ostringstream oss;
            oss << "image blur too high: sharpness_lap_var=" << sharpness_lap_var
                << " < " << gate.min_sharpness_lap_var;
            *reason = oss.str();
        }
        return false;
    }
    return true;
}

static std::array<double, 6> HandEyeJointDeltaLimitsRad()
{
    constexpr double kDegToRad = 3.14159265358979323846 / 180.0;
    return std::array<double, 6>{
        15.0 * kDegToRad,
        15.0 * kDegToRad,
        25.0 * kDegToRad,
        25.0 * kDegToRad,
        kHandEyeJ5BracketMaxDeltaDeg * kDegToRad,
        25.0 * kDegToRad};
}

static std::array<double, 6> HandEyePerMoveDeltaLimitsRad()
{
    // Per-move caps stay stricter than center-window caps, but keep enough span
    // to avoid excessive target skips during calibration sequencing.
    constexpr double kDegToRad = 3.14159265358979323846 / 180.0;
    return std::array<double, 6>{
        12.0 * kDegToRad,
        12.0 * kDegToRad,
        16.0 * kDegToRad,
        16.0 * kDegToRad,
        kHandEyeJ5BracketMaxDeltaDeg * kDegToRad,
        16.0 * kDegToRad};
}

static double HandEyeJ5CoverageToleranceRad()
{
    constexpr double kDegToRad = 3.14159265358979323846 / 180.0;
    const double tol_deg = std::clamp(
        EnvDoubleOrDefault("HAND_EYE_J5_COVERAGE_TOL_DEG", 3.0), 0.0, 15.0);
    return tol_deg * kDegToRad;
}

static bool ComputeHandEyeAcceptedJointDeltaRangeRad(const HandEyeCalibrationState& calib,
                                                     int joint_idx,
                                                     double* min_delta_rad,
                                                     double* max_delta_rad,
                                                     int* accepted_count = nullptr)
{
    if (min_delta_rad == nullptr || max_delta_rad == nullptr)
        return false;
    if (joint_idx < 0 || joint_idx >= 6)
        return false;
    if (calib.q_center_hw.size() != 6 || !calib.q_center_hw.allFinite())
        return false;

    double min_d = 0.0;
    double max_d = 0.0;
    int count = 0;
    for (const auto& s : calib.samples)
    {
        if (!s.accepted)
            continue;
        if (s.q_hw.size() != 6 || !s.q_hw.allFinite())
            continue;
        const double dq = s.q_hw[joint_idx] - calib.q_center_hw[joint_idx];
        min_d = std::min(min_d, dq);
        max_d = std::max(max_d, dq);
        ++count;
    }
    *min_delta_rad = min_d;
    *max_delta_rad = max_d;
    if (accepted_count)
        *accepted_count = count;
    return true;
}

static bool IsHandEyeJ5CoverageSatisfied(const HandEyeCalibrationState& calib,
                                         double* min_delta_rad = nullptr,
                                         double* max_delta_rad = nullptr)
{
    double min_d = 0.0;
    double max_d = 0.0;
    if (!ComputeHandEyeAcceptedJointDeltaRangeRad(calib, 4, &min_d, &max_d))
        return false;
    if (min_delta_rad)
        *min_delta_rad = min_d;
    if (max_delta_rad)
        *max_delta_rad = max_d;
    const double limit = std::max(0.0, calib.joint_delta_limit_rad[4]);
    const double req = std::max(0.0, limit - HandEyeJ5CoverageToleranceRad());
    return (min_d <= -req) && (max_d >= req);
}

static bool ShouldRetryHandEyeSamePose(const std::string& reject_reason)
{
    if (reject_reason.empty())
        return true;
    // Systematic geometric rejects almost never improve by recapturing the exact same pose.
    if (reject_reason.find("board pose solve failed") != std::string::npos)
        return false;
    if (reject_reason.find("duplicate accepted pose") != std::string::npos)
        return false;
    if (reject_reason.find("reproj_rmse too high") != std::string::npos)
        return false;
    if (reject_reason.find("charuco_count too low") != std::string::npos)
        return false;
    if (reject_reason.find("marker_count too low") != std::string::npos)
        return false;
    return true;
}

static std::string CompactHandEyeReasonForHmi(const std::string& reason)
{
    if (reason.empty())
        return "质量未达标";
    if (reason.find("board pose solve failed") != std::string::npos)
        return "板姿态求解失败";
    if (reason.find("marker_count too low") != std::string::npos)
        return "标记点不足";
    if (reason.find("charuco_count too low") != std::string::npos)
        return "角点不足";
    if (reason.find("reproj_rmse too high") != std::string::npos)
        return "重投影误差大";
    if (reason.find("reproj_rmse invalid") != std::string::npos)
        return "重投影无效";
    if (reason.find("sharpness invalid") != std::string::npos)
        return "清晰度无效";
    if (reason.find("image blur too high") != std::string::npos)
        return "图像模糊";
    if (reason.find("duplicate accepted pose") != std::string::npos)
        return "位姿重复";
    if (reason.find("capture pose drift") != std::string::npos)
        return "拍照时位姿漂移";
    if (reason.find("invalid q feedback") != std::string::npos)
        return "关节反馈异常";
    if (reason.find("fk failed") != std::string::npos)
        return "FK失败";
    if (reason.find("empty_image") != std::string::npos)
        return "图像为空";
    if (reason.find("empty_depth") != std::string::npos)
        return "深度为空";
    if (reason.find("save_rgb_failed") != std::string::npos)
        return "RGB保存失败";
    if (reason.find("save_depth_failed") != std::string::npos)
        return "深度保存失败";
    if (reason.find("depth_type_not_u16") != std::string::npos)
        return "深度格式错误";
    if (reason.find("save_pose_failed") != std::string::npos)
        return "位姿保存失败";
    if (reason.find("capture attempts exhausted") != std::string::npos)
        return "采样次数耗尽";
    if (reason.find("finalize failed") != std::string::npos)
        return "标定求解失败";
    if (reason.size() > 28)
        return reason.substr(0, 28) + "...";
    return reason;
}

static bool CheckHandEyeJointWindow(const Eigen::VectorXd& q_center_hw,
                                    const Eigen::VectorXd& q_target_hw,
                                    const std::array<double, 6>& limit_rad,
                                    std::string* reason)
{
    if (reason)
        reason->clear();
    if (q_center_hw.size() != 6 || q_target_hw.size() != 6 ||
        !q_center_hw.allFinite() || !q_target_hw.allFinite())
    {
        if (reason) *reason = "invalid joint vector";
        return false;
    }
    for (int i = 0; i < 6; ++i)
    {
        const double dq = std::abs(q_target_hw[i] - q_center_hw[i]);
        if (!(dq <= limit_rad[i]))
        {
            if (reason)
            {
                std::ostringstream oss;
                oss << "J" << (i + 1) << " delta " << dq << " > " << limit_rad[i];
                *reason = oss.str();
            }
            return false;
        }
    }
    return true;
}

static void WriteHandEyeSamplesCsv(const HandEyeCalibrationState& calib)
{
    if (calib.out_dir.empty())
        return;
    std::ofstream ofs(calib.out_dir / "samples.csv");
    if (!ofs.is_open())
        return;
    ofs.setf(std::ios::fixed);
    ofs.precision(9);
    ofs << "sample_idx,accepted,capture_unix_ms,image_path,depth_path,pose_path,annotated_path,reproj_rmse,sharpness_lap_var,marker_count,charuco_count,reject_reason";
    for (int i = 0; i < 6; ++i) ofs << ",q_hw" << i;
    for (int i = 0; i < 6; ++i) ofs << ",q_model" << i;
    for (int i = 0; i < 6; ++i) ofs << ",tool_pose" << i;
    for (int i = 0; i < 6; ++i) ofs << ",target_pose" << i;
    ofs << ",rvec0,rvec1,rvec2,tvec0,tvec1,tvec2\n";
    for (const auto& s : calib.samples)
    {
        ofs << s.sample_idx << "," << (s.accepted ? 1 : 0) << ","
            << s.capture_unix_ms << ","
            << s.image_path << "," << s.depth_path << ","
            << s.pose_path << "," << s.annotated_path << ","
            << s.reproj_rmse << "," << s.sharpness_lap_var << "," << s.marker_count << "," << s.charuco_count << ",";
        std::string reject_reason = s.reject_reason;
        std::replace(reject_reason.begin(), reject_reason.end(), ',', ';');
        ofs << reject_reason;
        for (int i = 0; i < 6; ++i) ofs << "," << s.q_hw[i];
        for (int i = 0; i < 6; ++i) ofs << "," << s.q_model[i];
        for (int i = 0; i < 6; ++i) ofs << "," << s.tool_pose[i];
        for (int i = 0; i < 6; ++i) ofs << "," << s.target_pose[i];
        ofs << "," << s.rvec_target_to_cam[0] << "," << s.rvec_target_to_cam[1] << "," << s.rvec_target_to_cam[2]
            << "," << s.tvec_target_to_cam[0] << "," << s.tvec_target_to_cam[1] << "," << s.tvec_target_to_cam[2]
            << "\n";
    }
}

static void WriteHandEyeQualityAcceptedCsv(const HandEyeCalibrationState& calib)
{
    if (calib.out_dir.empty())
        return;
    std::ofstream ofs(calib.out_dir / "quality_accepted_samples.csv");
    if (!ofs.is_open())
        return;

    ofs.setf(std::ios::fixed);
    ofs.precision(9);
    ofs << "accepted_idx,sample_idx,capture_unix_ms,rgb_path,depth_path,pose_path,annotated_path,reproj_rmse,sharpness_lap_var,marker_count,charuco_count";
    for (int i = 0; i < 6; ++i) ofs << ",tool_pose" << i;
    for (int i = 0; i < 6; ++i) ofs << ",q_hw" << i;
    ofs << "\n";

    int accepted_idx = 0;
    for (const auto& s : calib.samples)
    {
        if (!s.accepted)
            continue;
        const std::filesystem::path rgb_abs =
            s.image_path.empty() ? std::filesystem::path{} : std::filesystem::absolute(calib.out_dir / s.image_path);
        const std::filesystem::path depth_abs =
            s.depth_path.empty() ? std::filesystem::path{} : std::filesystem::absolute(calib.out_dir / s.depth_path);
        const std::filesystem::path pose_abs =
            s.pose_path.empty() ? std::filesystem::path{} : std::filesystem::absolute(calib.out_dir / s.pose_path);
        const std::filesystem::path ann_abs =
            s.annotated_path.empty() ? std::filesystem::path{} : std::filesystem::absolute(calib.out_dir / s.annotated_path);

        ofs << accepted_idx << "," << s.sample_idx << ","
            << s.capture_unix_ms << ","
            << rgb_abs.string() << "," << depth_abs.string() << ","
            << pose_abs.string() << "," << ann_abs.string() << ","
            << s.reproj_rmse << "," << s.sharpness_lap_var << ","
            << s.marker_count << "," << s.charuco_count;
        for (int i = 0; i < 6; ++i) ofs << "," << s.tool_pose[i];
        for (int i = 0; i < 6; ++i) ofs << "," << s.q_hw[i];
        ofs << "\n";
        ++accepted_idx;
    }
}

static bool FinalizeHandEyeCalibration(HandEyeCalibrationState& calib,
                                       std::array<double, 6>* tool_to_camera_pose_out,
                                       std::string* error)
{
    if (error)
        error->clear();
    if (calib.accepted_samples < kHandEyeRequiredSamples)
    {
        if (error) *error = "accepted samples < " + std::to_string(kHandEyeRequiredSamples);
        return false;
    }

    struct HandEyeMethodSpec
    {
        const char* name;
        cv::HandEyeCalibrationMethod flag;
    };
    static const std::array<HandEyeMethodSpec, 5> kMethodSpecs{{
        {"TSAI", cv::CALIB_HAND_EYE_TSAI},
        {"PARK", cv::CALIB_HAND_EYE_PARK},
        {"HORAUD", cv::CALIB_HAND_EYE_HORAUD},
        {"ANDREFF", cv::CALIB_HAND_EYE_ANDREFF},
        {"DANIILIDIS", cv::CALIB_HAND_EYE_DANIILIDIS},
    }};

    std::string method_pref = "AUTO";
    if (const char* v = std::getenv("HAND_EYE_METHOD"); v && v[0] != '\0')
        method_pref = v;
    std::transform(method_pref.begin(), method_pref.end(), method_pref.begin(),
                   [](unsigned char ch) { return static_cast<char>(std::toupper(ch)); });

    std::vector<HandEyeMethodSpec> methods_to_try;
    if (method_pref == "AUTO")
    {
        methods_to_try.assign(kMethodSpecs.begin(), kMethodSpecs.end());
    }
    else
    {
        for (const auto& spec : kMethodSpecs)
        {
            if (method_pref == spec.name)
            {
                methods_to_try.push_back(spec);
                break;
            }
        }
        if (methods_to_try.empty())
        {
            if (error)
            {
                *error = "invalid HAND_EYE_METHOD=" + method_pref +
                         " (supported: AUTO/TSAI/PARK/HORAUD/ANDREFF/DANIILIDIS)";
            }
            return false;
        }
    }

    struct HandEyeSolveResult
    {
        bool ok{false};
        std::string tag;
        std::string method_name;
        HandEyeConsistencyMetrics metrics_subset;
        HandEyeConsistencyMetrics metrics_all;
        Eigen::Matrix4d T_cam2tool{Eigen::Matrix4d::Identity()};
        double score{std::numeric_limits<double>::infinity()};
        int pair_count{0};
        std::string report;
    };

    auto metric_score = [](const HandEyeConsistencyMetrics& m) -> double {
        if (!m.valid)
            return std::numeric_limits<double>::infinity();
        return m.translation_rmse_mm + 10.0 * m.rotation_rmse_deg;
    };

    auto solve_with_rows = [&](const std::vector<int>* row_subset,
                               int min_pairs_required,
                               const std::string& tag) -> HandEyeSolveResult {
        HandEyeSolveResult out;
        out.tag = tag;

        std::vector<int> rows;
        if (row_subset && !row_subset->empty())
        {
            rows = *row_subset;
        }
        else
        {
            rows.reserve(calib.samples.size());
            for (std::size_t i = 0; i < calib.samples.size(); ++i)
                rows.push_back(static_cast<int>(i));
        }

        std::vector<cv::Mat> R_gripper2base;
        std::vector<cv::Mat> t_gripper2base;
        std::vector<cv::Mat> R_target2cam;
        std::vector<cv::Mat> t_target2cam;
        R_gripper2base.reserve(rows.size());
        t_gripper2base.reserve(rows.size());
        R_target2cam.reserve(rows.size());
        t_target2cam.reserve(rows.size());

        for (int row : rows)
        {
            if (row < 0 || row >= static_cast<int>(calib.samples.size()))
                continue;
            const auto& s = calib.samples[static_cast<std::size_t>(row)];
            if (!s.accepted)
                continue;
            if (s.tool_pose.size() != 6 || !s.tool_pose.allFinite())
                continue;
            if (!std::isfinite(s.rvec_target_to_cam[0]) || !std::isfinite(s.rvec_target_to_cam[1]) ||
                !std::isfinite(s.rvec_target_to_cam[2]) || !std::isfinite(s.tvec_target_to_cam[0]) ||
                !std::isfinite(s.tvec_target_to_cam[1]) || !std::isfinite(s.tvec_target_to_cam[2]))
                continue;

            const Eigen::Matrix4d T_gripper2base = PoseVecToMatrix(s.tool_pose);
            cv::Mat Rg = (cv::Mat_<double>(3, 3) <<
                T_gripper2base(0, 0), T_gripper2base(0, 1), T_gripper2base(0, 2),
                T_gripper2base(1, 0), T_gripper2base(1, 1), T_gripper2base(1, 2),
                T_gripper2base(2, 0), T_gripper2base(2, 1), T_gripper2base(2, 2));
            cv::Mat tg = (cv::Mat_<double>(3, 1) <<
                T_gripper2base(0, 3), T_gripper2base(1, 3), T_gripper2base(2, 3));
            cv::Mat Rt;
            cv::Rodrigues(s.rvec_target_to_cam, Rt);
            cv::Mat tt = (cv::Mat_<double>(3, 1) <<
                s.tvec_target_to_cam[0], s.tvec_target_to_cam[1], s.tvec_target_to_cam[2]);
            R_gripper2base.push_back(Rg);
            t_gripper2base.push_back(tg);
            R_target2cam.push_back(Rt);
            t_target2cam.push_back(tt);
        }

        out.pair_count = static_cast<int>(R_gripper2base.size());
        if (out.pair_count < min_pairs_required)
        {
            std::ostringstream oss;
            oss << tag << ": pair_count=" << out.pair_count
                << " < required=" << min_pairs_required;
            out.report = oss.str();
            return out;
        }

        bool have_best = false;
        std::string best_method_name;
        HandEyeConsistencyMetrics best_metrics_subset;
        Eigen::Matrix4d best_T_cam2tool = Eigen::Matrix4d::Identity();
        double best_score = std::numeric_limits<double>::infinity();
        std::ostringstream solve_report;
        solve_report.setf(std::ios::fixed);
        solve_report.precision(3);
        solve_report << "pairs=" << out.pair_count << " ";

        for (const auto& spec : methods_to_try)
        {
            try
            {
                cv::Mat R_cam2gripper;
                cv::Mat t_cam2gripper;
                cv::calibrateHandEye(R_gripper2base, t_gripper2base,
                                     R_target2cam, t_target2cam,
                                     R_cam2gripper, t_cam2gripper,
                                     spec.flag);

                if (R_cam2gripper.rows != 3 || R_cam2gripper.cols != 3 ||
                    t_cam2gripper.rows != 3 || t_cam2gripper.cols != 1)
                {
                    solve_report << spec.name << ":invalid_output ";
                    continue;
                }

                Eigen::Matrix4d T_cam2tool = Eigen::Matrix4d::Identity();
                bool finite_ok = true;
                for (int r = 0; r < 3; ++r)
                {
                    for (int c = 0; c < 3; ++c)
                    {
                        const double v = R_cam2gripper.at<double>(r, c);
                        if (!std::isfinite(v))
                            finite_ok = false;
                        T_cam2tool(r, c) = v;
                    }
                    const double v = t_cam2gripper.at<double>(r, 0);
                    if (!std::isfinite(v))
                        finite_ok = false;
                    T_cam2tool(r, 3) = v;
                }
                if (!finite_ok)
                {
                    solve_report << spec.name << ":non_finite ";
                    continue;
                }

                std::vector<int> eval_rows;
                std::vector<int> eval_sample_indices;
                std::vector<Eigen::Matrix4d> target_in_base;
                BuildHandEyeTargetInBase(calib.samples,
                                         T_cam2tool,
                                         row_subset,
                                         &eval_rows,
                                         &eval_sample_indices,
                                         &target_in_base);
                const HandEyeConsistencyMetrics metrics_subset =
                    EvaluateTargetInBaseConsistency(target_in_base);
                if (!metrics_subset.valid)
                {
                    solve_report << spec.name << ":metric_invalid ";
                    continue;
                }

                const double score = metric_score(metrics_subset);
                solve_report << spec.name << "(t=" << metrics_subset.translation_rmse_mm
                             << "mm,r=" << metrics_subset.rotation_rmse_deg
                             << "deg,score=" << score << ") ";

                const bool better =
                    (!have_best) ||
                    (metrics_subset.translation_rmse_mm < best_metrics_subset.translation_rmse_mm - 1e-9) ||
                    (std::abs(metrics_subset.translation_rmse_mm - best_metrics_subset.translation_rmse_mm) <= 1e-9 &&
                     metrics_subset.rotation_rmse_deg < best_metrics_subset.rotation_rmse_deg - 1e-9) ||
                    (std::abs(metrics_subset.translation_rmse_mm - best_metrics_subset.translation_rmse_mm) <= 1e-9 &&
                     std::abs(metrics_subset.rotation_rmse_deg - best_metrics_subset.rotation_rmse_deg) <= 1e-9 &&
                     score < best_score - 1e-9);
                if (better)
                {
                    have_best = true;
                    best_method_name = spec.name;
                    best_metrics_subset = metrics_subset;
                    best_T_cam2tool = T_cam2tool;
                    best_score = score;
                }
            }
            catch (const cv::Exception& e)
            {
                solve_report << spec.name << ":cv_exception(" << e.what() << ") ";
            }
            catch (const std::exception& e)
            {
                solve_report << spec.name << ":exception(" << e.what() << ") ";
            }
        }

        out.report = solve_report.str();
        if (!have_best)
            return out;

        out.ok = true;
        out.method_name = best_method_name;
        out.metrics_subset = best_metrics_subset;
        out.T_cam2tool = best_T_cam2tool;
        out.score = best_score;
        out.metrics_all = EvaluateHandEyeConsistency(calib.samples, out.T_cam2tool);
        return out;
    };

    const int baseline_min_pairs = std::max(kHandEyeRequiredSamples, 6);
    HandEyeSolveResult baseline = solve_with_rows(nullptr, baseline_min_pairs, "baseline");
    if (!baseline.ok)
    {
        if (error)
            *error = "baseline hand-eye solve failed; details: " + baseline.report;
        return false;
    }

    std::vector<int> accepted_rows;
    accepted_rows.reserve(calib.samples.size());
    for (std::size_t i = 0; i < calib.samples.size(); ++i)
    {
        if (calib.samples[i].accepted)
            accepted_rows.push_back(static_cast<int>(i));
    }
    std::vector<int> outlier_rows;
    std::vector<int> outlier_sample_indices;
    std::vector<Eigen::Matrix4d> outlier_target_in_base;
    BuildHandEyeTargetInBase(calib.samples,
                             baseline.T_cam2tool,
                             &accepted_rows,
                             &outlier_rows,
                             &outlier_sample_indices,
                             &outlier_target_in_base);
    const HandEyeOutlierReport outlier_report =
        AnalyzeHandEyeOutliers(outlier_rows, outlier_sample_indices, outlier_target_in_base);

    std::string outlier_sample_ids_csv = "none";
    if (outlier_report.valid && outlier_report.outlier_samples > 0)
    {
        std::ostringstream oss;
        bool first = true;
        for (const auto& rec : outlier_report.records)
        {
            if (!rec.outlier)
                continue;
            if (!first)
                oss << ",";
            oss << rec.sample_idx;
            first = false;
        }
        outlier_sample_ids_csv = first ? std::string("none") : oss.str();
    }
    {
        std::ofstream ofs(calib.out_dir / "outlier_samples.csv");
        if (ofs.is_open())
        {
            ofs.setf(std::ios::fixed);
            ofs.precision(6);
            ofs << "rank,sample_idx,row_index,outlier,translation_err_mm,rotation_err_deg,severity\n";
            if (outlier_report.valid)
            {
                for (std::size_t i = 0; i < outlier_report.records.size(); ++i)
                {
                    const auto& rec = outlier_report.records[i];
                    ofs << i << "," << rec.sample_idx << "," << rec.row_index << ","
                        << (rec.outlier ? 1 : 0) << ","
                        << rec.translation_err_mm << "," << rec.rotation_err_deg << ","
                        << rec.severity << "\n";
                }
            }
        }
    }

    const bool strict_refit_enable = (EnvIntOrDefault("HAND_EYE_STRICT_REFIT_ENABLE", 1) != 0);
    const int strict_min_inliers =
        std::clamp(EnvIntOrDefault("HAND_EYE_STRICT_MIN_INLIERS", 20), 6, 2048);
    const double strict_max_outlier_ratio =
        std::clamp(EnvDoubleOrDefault("HAND_EYE_STRICT_MAX_OUTLIER_RATIO", 0.45), 0.0, 0.98);
    bool strict_refit_attempted = false;
    bool strict_refit_applied = false;
    HandEyeSolveResult refined;
    HandEyeSolveResult selected = baseline;
    if (strict_refit_enable && outlier_report.valid && outlier_report.outlier_samples > 0)
    {
        strict_refit_attempted = true;
        const double outlier_ratio = (outlier_report.total_samples > 0)
                                         ? (static_cast<double>(outlier_report.outlier_samples) /
                                            static_cast<double>(outlier_report.total_samples))
                                         : 1.0;
        if (outlier_report.inlier_samples >= strict_min_inliers &&
            outlier_ratio <= strict_max_outlier_ratio)
        {
            std::vector<int> inlier_rows;
            inlier_rows.reserve(static_cast<std::size_t>(outlier_report.inlier_samples));
            for (const auto& rec : outlier_report.records)
            {
                if (!rec.outlier)
                    inlier_rows.push_back(rec.row_index);
            }
            refined = solve_with_rows(&inlier_rows, strict_min_inliers, "inlier_refit");
            if (refined.ok)
            {
                const double baseline_all_score = metric_score(baseline.metrics_all);
                const double refined_all_score = metric_score(refined.metrics_all);
                if ((!std::isfinite(baseline_all_score) && std::isfinite(refined_all_score)) ||
                    (std::isfinite(refined_all_score) && refined_all_score < baseline_all_score - 1e-9))
                {
                    selected = refined;
                    strict_refit_applied = true;
                }
            }
        }
    }

    if (outlier_report.valid)
    {
        std::cout << "[main:case 400][strict_review] total=" << outlier_report.total_samples
                  << " inliers=" << outlier_report.inlier_samples
                  << " outliers=" << outlier_report.outlier_samples
                  << " threshold_t_mm=" << outlier_report.threshold_t_mm
                  << " threshold_r_deg=" << outlier_report.threshold_r_deg << "\n";
        if (outlier_report.outlier_samples > 0)
        {
            std::cout << "[main:case 400][strict_review] proposed_outliers(sample_idx)="
                      << outlier_sample_ids_csv << "\n";
        }
    }
    if (strict_refit_attempted)
    {
        std::cout << "[main:case 400][strict_review] refit_attempted=1"
                  << " applied=" << (strict_refit_applied ? 1 : 0)
                  << " baseline_method=" << baseline.method_name
                  << " baseline_all_score=" << metric_score(baseline.metrics_all)
                  << (refined.ok ? (" refined_method=" + refined.method_name) : " refined_method=none")
                  << (refined.ok ? (" refined_all_score=" + std::to_string(metric_score(refined.metrics_all))) : "")
                  << "\n";
    }

    const Eigen::Matrix4d T_cam2tool = selected.T_cam2tool;
    const Eigen::Matrix4d T_tool2cam = T_cam2tool.inverse();
    const Eigen::VectorXd pose_tool2cam = MatrixToPoseVec(T_tool2cam);
    const Eigen::VectorXd pose_cam2tool = MatrixToPoseVec(T_cam2tool);
    const HandEyeConsistencyMetrics final_metrics =
        selected.metrics_all.valid ? selected.metrics_all : selected.metrics_subset;
    std::vector<int> final_outlier_rows;
    std::vector<int> final_outlier_sample_indices;
    std::vector<Eigen::Matrix4d> final_outlier_target_in_base;
    BuildHandEyeTargetInBase(calib.samples,
                             selected.T_cam2tool,
                             &accepted_rows,
                             &final_outlier_rows,
                             &final_outlier_sample_indices,
                             &final_outlier_target_in_base);
    const HandEyeOutlierReport final_outlier_report =
        AnalyzeHandEyeOutliers(final_outlier_rows,
                               final_outlier_sample_indices,
                               final_outlier_target_in_base);

    const bool final_gate_enable = (EnvIntOrDefault("HAND_EYE_FINAL_GATE_ENABLE", 1) != 0);
    const double final_gate_max_t_mm =
        std::clamp(EnvDoubleOrDefault("HAND_EYE_FINAL_MAX_TRANS_RMSE_MM", 8.0), 0.5, 2000.0);
    const double final_gate_max_r_deg =
        std::clamp(EnvDoubleOrDefault("HAND_EYE_FINAL_MAX_ROT_RMSE_DEG", 1.0), 0.05, 180.0);
    const int final_gate_min_inliers =
        std::clamp(EnvIntOrDefault("HAND_EYE_FINAL_MIN_INLIERS", kHandEyeRequiredSamples), 6, 2048);
    const double final_gate_max_outlier_ratio =
        std::clamp(EnvDoubleOrDefault("HAND_EYE_FINAL_MAX_OUTLIER_RATIO", 0.35), 0.0, 0.99);
    const double final_outlier_ratio =
        (final_outlier_report.valid && final_outlier_report.total_samples > 0)
            ? (static_cast<double>(final_outlier_report.outlier_samples) /
               static_cast<double>(final_outlier_report.total_samples))
            : 0.0;
    const bool final_metric_gate_ok =
        final_metrics.valid &&
        final_metrics.accepted_samples >= kHandEyeRequiredSamples &&
        final_metrics.translation_rmse_mm <= final_gate_max_t_mm &&
        final_metrics.rotation_rmse_deg <= final_gate_max_r_deg;
    const bool final_outlier_gate_ok =
        !final_outlier_report.valid ||
        (final_outlier_report.inlier_samples >= final_gate_min_inliers &&
         final_outlier_ratio <= final_gate_max_outlier_ratio);
    const bool final_quality_ok =
        !final_gate_enable || (final_metric_gate_ok && final_outlier_gate_ok);
    if (!final_quality_ok)
    {
        std::ostringstream oss;
        oss.setf(std::ios::fixed);
        oss.precision(3);
        oss << "quality_gate: t_rmse_mm=" << final_metrics.translation_rmse_mm
            << " r_rmse_deg=" << final_metrics.rotation_rmse_deg
            << " gate_t_mm<=" << final_gate_max_t_mm
            << " gate_r_deg<=" << final_gate_max_r_deg;
        if (final_outlier_report.valid)
        {
            oss << " inliers=" << final_outlier_report.inlier_samples
                << "/" << final_outlier_report.total_samples
                << " outlier_ratio=" << final_outlier_ratio
                << " gate_inliers>=" << final_gate_min_inliers
                << " gate_outlier_ratio<=" << final_gate_max_outlier_ratio;
        }
        if (error)
            *error = oss.str();
        return false;
    }
    if (tool_to_camera_pose_out)
    {
        for (int i = 0; i < 6; ++i)
            (*tool_to_camera_pose_out)[i] = pose_tool2cam[i];
    }

    cv::FileStorage fs((calib.out_dir / "handeye_result.yml").string(), cv::FileStorage::WRITE);
    if (fs.isOpened())
    {
        fs << "method" << ("CALIB_HAND_EYE_" + selected.method_name);
        fs << "solve_tag" << selected.tag;
        fs << "accepted_samples" << calib.accepted_samples;
        fs << "consistency_translation_rmse_mm" << final_metrics.translation_rmse_mm;
        fs << "consistency_rotation_rmse_deg" << final_metrics.rotation_rmse_deg;
        fs << "subset_translation_rmse_mm" << selected.metrics_subset.translation_rmse_mm;
        fs << "subset_rotation_rmse_deg" << selected.metrics_subset.rotation_rmse_deg;
        fs << "board_squares_x" << calib.board_squares_x;
        fs << "board_squares_y" << calib.board_squares_y;
        fs << "board_square_size_m" << calib.board_square_size_m;
        fs << "board_marker_size_m" << calib.board_marker_size_m;
        fs << "method_pref" << method_pref;
        fs << "method_report" << selected.report;
        fs << "baseline_method" << ("CALIB_HAND_EYE_" + baseline.method_name);
        fs << "baseline_method_report" << baseline.report;
        fs << "baseline_subset_translation_rmse_mm" << baseline.metrics_subset.translation_rmse_mm;
        fs << "baseline_subset_rotation_rmse_deg" << baseline.metrics_subset.rotation_rmse_deg;
        fs << "baseline_all_translation_rmse_mm" << baseline.metrics_all.translation_rmse_mm;
        fs << "baseline_all_rotation_rmse_deg" << baseline.metrics_all.rotation_rmse_deg;
        if (refined.ok)
        {
            fs << "refined_method" << ("CALIB_HAND_EYE_" + refined.method_name);
            fs << "refined_method_report" << refined.report;
            fs << "refined_subset_translation_rmse_mm" << refined.metrics_subset.translation_rmse_mm;
            fs << "refined_subset_rotation_rmse_deg" << refined.metrics_subset.rotation_rmse_deg;
            fs << "refined_all_translation_rmse_mm" << refined.metrics_all.translation_rmse_mm;
            fs << "refined_all_rotation_rmse_deg" << refined.metrics_all.rotation_rmse_deg;
        }
        fs << "strict_review_valid" << (outlier_report.valid ? 1 : 0);
        fs << "strict_refit_attempted" << (strict_refit_attempted ? 1 : 0);
        fs << "strict_refit_applied" << (strict_refit_applied ? 1 : 0);
        fs << "final_gate_enable" << (final_gate_enable ? 1 : 0);
        fs << "final_gate_max_t_mm" << final_gate_max_t_mm;
        fs << "final_gate_max_r_deg" << final_gate_max_r_deg;
        fs << "final_gate_min_inliers" << final_gate_min_inliers;
        fs << "final_gate_max_outlier_ratio" << final_gate_max_outlier_ratio;
        fs << "final_quality_ok" << (final_quality_ok ? 1 : 0);
        fs << "outlier_sample_ids_csv" << outlier_sample_ids_csv;
        if (outlier_report.valid)
        {
            fs << "outlier_total_samples" << outlier_report.total_samples;
            fs << "outlier_inlier_samples" << outlier_report.inlier_samples;
            fs << "outlier_outlier_samples" << outlier_report.outlier_samples;
            fs << "outlier_median_t_mm" << outlier_report.median_t_mm;
            fs << "outlier_median_r_deg" << outlier_report.median_r_deg;
            fs << "outlier_mad_t_mm" << outlier_report.mad_t_mm;
            fs << "outlier_mad_r_deg" << outlier_report.mad_r_deg;
            fs << "outlier_threshold_t_mm" << outlier_report.threshold_t_mm;
            fs << "outlier_threshold_r_deg" << outlier_report.threshold_r_deg;
        }
        fs << "tool_to_camera_pose_xyzrpy" << "[";
        for (int i = 0; i < 6; ++i) fs << pose_tool2cam[i];
        fs << "]";
        fs << "camera_to_tool_pose_xyzrpy" << "[";
        for (int i = 0; i < 6; ++i) fs << pose_cam2tool[i];
        fs << "]";
        fs << "T_tool_to_camera" << "[";
        for (int r = 0; r < 4; ++r)
            for (int c = 0; c < 4; ++c)
                fs << T_tool2cam(r, c);
        fs << "]";
        fs << "T_camera_to_tool" << "[";
        for (int r = 0; r < 4; ++r)
            for (int c = 0; c < 4; ++c)
                fs << T_cam2tool(r, c);
        fs << "]";
        fs.release();
    }

    std::ofstream summary(calib.out_dir / "summary.txt");
    if (summary.is_open())
    {
        summary << "accepted_samples=" << calib.accepted_samples << "\n";
        summary << "planned_samples=" << calib.targets.size() << "\n";
        summary << "method=CALIB_HAND_EYE_" << selected.method_name << "\n";
        summary << "solve_tag=" << selected.tag << "\n";
        summary << "consistency_translation_rmse_mm=" << final_metrics.translation_rmse_mm << "\n";
        summary << "consistency_rotation_rmse_deg=" << final_metrics.rotation_rmse_deg << "\n";
        summary << "subset_translation_rmse_mm=" << selected.metrics_subset.translation_rmse_mm << "\n";
        summary << "subset_rotation_rmse_deg=" << selected.metrics_subset.rotation_rmse_deg << "\n";
        summary << "tool_to_camera_pose_xyzrpy=" << pose_tool2cam.transpose() << "\n";
        summary << "camera_to_tool_pose_xyzrpy=" << pose_cam2tool.transpose() << "\n";
        summary << "board=Charuco " << calib.board_squares_x << "x" << calib.board_squares_y
                << ", square=" << calib.board_square_size_m
                << "m, marker=" << calib.board_marker_size_m << "m\n";
        summary << "method_pref=" << method_pref << "\n";
        summary << "method_report=" << selected.report << "\n";
        summary << "baseline_method=CALIB_HAND_EYE_" << baseline.method_name << "\n";
        summary << "baseline_method_report=" << baseline.report << "\n";
        summary << "baseline_subset_translation_rmse_mm=" << baseline.metrics_subset.translation_rmse_mm << "\n";
        summary << "baseline_subset_rotation_rmse_deg=" << baseline.metrics_subset.rotation_rmse_deg << "\n";
        summary << "baseline_all_translation_rmse_mm=" << baseline.metrics_all.translation_rmse_mm << "\n";
        summary << "baseline_all_rotation_rmse_deg=" << baseline.metrics_all.rotation_rmse_deg << "\n";
        if (refined.ok)
        {
            summary << "refined_method=CALIB_HAND_EYE_" << refined.method_name << "\n";
            summary << "refined_method_report=" << refined.report << "\n";
            summary << "refined_subset_translation_rmse_mm=" << refined.metrics_subset.translation_rmse_mm << "\n";
            summary << "refined_subset_rotation_rmse_deg=" << refined.metrics_subset.rotation_rmse_deg << "\n";
            summary << "refined_all_translation_rmse_mm=" << refined.metrics_all.translation_rmse_mm << "\n";
            summary << "refined_all_rotation_rmse_deg=" << refined.metrics_all.rotation_rmse_deg << "\n";
        }
        summary << "strict_review_valid=" << (outlier_report.valid ? 1 : 0) << "\n";
        summary << "strict_refit_attempted=" << (strict_refit_attempted ? 1 : 0) << "\n";
        summary << "strict_refit_applied=" << (strict_refit_applied ? 1 : 0) << "\n";
        summary << "final_gate_enable=" << (final_gate_enable ? 1 : 0) << "\n";
        summary << "final_gate_max_t_mm=" << final_gate_max_t_mm << "\n";
        summary << "final_gate_max_r_deg=" << final_gate_max_r_deg << "\n";
        summary << "final_gate_min_inliers=" << final_gate_min_inliers << "\n";
        summary << "final_gate_max_outlier_ratio=" << final_gate_max_outlier_ratio << "\n";
        summary << "final_quality_ok=" << (final_quality_ok ? 1 : 0) << "\n";
        summary << "outlier_sample_ids_csv=" << outlier_sample_ids_csv << "\n";
        if (outlier_report.valid)
        {
            summary << "outlier_total_samples=" << outlier_report.total_samples << "\n";
            summary << "outlier_inlier_samples=" << outlier_report.inlier_samples << "\n";
            summary << "outlier_outlier_samples=" << outlier_report.outlier_samples << "\n";
            summary << "outlier_median_t_mm=" << outlier_report.median_t_mm << "\n";
            summary << "outlier_median_r_deg=" << outlier_report.median_r_deg << "\n";
            summary << "outlier_mad_t_mm=" << outlier_report.mad_t_mm << "\n";
            summary << "outlier_mad_r_deg=" << outlier_report.mad_r_deg << "\n";
            summary << "outlier_threshold_t_mm=" << outlier_report.threshold_t_mm << "\n";
            summary << "outlier_threshold_r_deg=" << outlier_report.threshold_r_deg << "\n";
        }
        summary << "quality_accepted_csv=quality_accepted_samples.csv\n";
        summary << "outlier_csv=outlier_samples.csv\n";
        summary << "board_png=charuco_board.png\n";
    }
    return true;
}

static void set_background_for_current_thread(int nice_value, int cpu_index);

static std::thread StartUiHttpServer(int port)
{
    return std::thread([port]
                       {
        set_background_for_current_thread(/*nice=*/8, /*cpu_index=*/-1);
        httplib::Server svr;

        svr.Get("/", [](const httplib::Request&, httplib::Response& res){
            g_ui_cmd.src_req.store((int)ControlSource::HMI, std::memory_order_relaxed);
            g_ui_cmd.start_req.store(1, std::memory_order_relaxed);
            // Prefer project-root index.html (works when running from ./build), then cwd fallback.
            std::string html = LoadTextFile("../index.html");
            if (html.empty())
                html = LoadTextFile("index.html");
            if (html.empty())
            {
                res.status = 500;
                res.set_content("index.html not found\n", "text/plain; charset=utf-8");
                return;
            }
            res.set_content(html, "text/html; charset=utf-8");
        });

        svr.Get("/video_stub", [](const httplib::Request&, httplib::Response& res){
            std::vector<unsigned char> jpeg;
            {
                std::lock_guard<std::mutex> lk(g_hmi_camera_frame_mtx);
                jpeg = g_hmi_camera_frame_jpeg;
            }
            if (jpeg.empty())
            {
                res.status = 204;
                return;
            }
            res.set_header("Cache-Control", "no-store, no-cache, must-revalidate, max-age=0");
            res.set_header("Pragma", "no-cache");
            res.set_content(reinterpret_cast<const char*>(jpeg.data()), jpeg.size(), "image/jpeg");
        });

        svr.Get("/api/status", [](const httplib::Request&, httplib::Response& res){
            std::ostringstream oss;
            {
                std::lock_guard<std::mutex> lk(g_ui_st.m);
                oss << "src=" << (g_ui_st.src==ControlSource::AutoPLC ? "auto(plc)" : "hmi") << "\n";
                oss << "hmi_motion_enabled=" << (g_ui_st.hmi_motion_enabled ? 1 : 0) << "\n";
                oss << "ui_mode=" << (g_ui_st.ui_mode==UiMode::Joint ? "joint" : "cart") << "\n";
                oss << "plc_mode=" << g_ui_st.plc_mode << "\n";
                oss << "plc_errno=" << g_ui_st.plc_errno << "\n";
                oss << "last_errno=" << g_ui_st.last_errno << "\n";
                oss << "last_hmi_plc_case=" << g_ui_st.last_hmi_plc_case << "\n";
                oss << "motion_active=" << (g_ui_st.motion_active ? 1 : 0) << "\n";
                oss << "motion_pending=" << (g_ui_st.motion_pending ? 1 : 0) << "\n";
                oss << "moving=" << (g_ui_st.moving ? 1 : 0) << "\n";
                oss << "rtlog_enable=" << (g_ui_st.rtlog_enable ? 1 : 0) << "\n";
                oss << "rtlog_n=" << g_ui_st.rtlog_n << "\n";
                oss << "rtlog_path=" << g_ui_st.rtlog_path << "\n";
                oss << "rtlog_label=" << g_ui_st.rtlog_label << "\n";
                oss << "jog_active=" << (g_ui_st.jog_active ? 1 : 0) << "\n";
                oss << "jog_mode=" << g_ui_st.jog_mode << "\n";
                oss << "jog_sigma=" << g_ui_st.jog_sigma << "\n";
                oss << "feedback_ready=" << (g_ui_st.feedback_ready ? 1 : 0) << "\n";
                oss << "motion_ready=" << (g_ui_st.motion_ready ? 1 : 0) << "\n";
                oss << "e_stop_latched=" << (g_ui_st.e_stop_latched ? 1 : 0) << "\n";
                oss << "hmi_notice_seq=" << g_ui_st.hmi_notice_seq << "\n";
                oss << "hmi_notice=" << g_ui_st.hmi_notice << "\n";
                oss << "ec_comm_fault_active=" << (g_ui_st.ec_comm_fault_active ? 1 : 0) << "\n";
                oss << "ec_fault_axis=" << g_ui_st.ec_fault_axis << "\n";
                oss << "ec_fault_cause=" << g_ui_st.ec_fault_cause << "\n";
                oss << "ec_fault_cause_text=" << g_ui_st.ec_fault_cause_text << "\n";
                oss << "ec_fault_flags=" << g_ui_st.ec_fault_flags << "\n";
                oss << "ec_fault_hw_score=" << g_ui_st.ec_fault_hw_score << "\n";
                oss << "ec_fault_sw_score=" << g_ui_st.ec_fault_sw_score << "\n";
                oss << "ec_rt_lag_ns=" << g_ui_st.ec_rt_lag_ns << "\n";
                oss << "speed_pct=" << g_ui_st.speed_pct << "\n";
                oss << "camera_connected=" << (g_ui_st.camera_connected ? 1 : 0) << "\n";
                oss << "camera_pose=";
                for(int i=0;i<6;i++) oss << g_ui_st.camera_pose[i] << (i==5?'\n':',');
                oss << "q_meas=";
                for(int i=0;i<6;i++) oss << g_ui_st.q_meas[i] << (i==5?'\n':',');
                oss << "q_model=";
                for(int i=0;i<6;i++) oss << g_ui_st.q_model[i] << (i==5?'\n':',');
                oss << "pose=";
                for(int i=0;i<6;i++) oss << g_ui_st.tool_pose[i] << (i==5?'\n':',');
                oss << "ec_status_word=";
                for(int i=0;i<6;i++) oss << g_ui_st.ec_status_word[i] << (i==5?'\n':',');
                oss << "ec_mode_display=";
                for(int i=0;i<6;i++) oss << g_ui_st.ec_mode_display[i] << (i==5?'\n':',');
                oss << "ec_error_code=";
                for(int i=0;i<6;i++) oss << g_ui_st.ec_error_code[i] << (i==5?'\n':',');
                oss << "ec_following_error=";
                for(int i=0;i<6;i++) oss << g_ui_st.ec_following_error[i] << (i==5?'\n':',');
            }
            res.set_content(oss.str(), "text/plain; charset=utf-8");
        });

        svr.Get("/api/state", [](const httplib::Request&, httplib::Response& res){
            // JSON state used by the richer index.html dashboard.
            std::ostringstream oss;
            std::lock_guard<std::mutex> lk(g_ui_st.m);
            oss << "{";
            oss << "\"running\":" << (g_ui_st.moving ? "true" : "false") << ",";
            oss << "\"motion_active\":" << (g_ui_st.motion_active ? "true" : "false") << ",";
            oss << "\"motion_pending\":" << (g_ui_st.motion_pending ? "true" : "false") << ",";
            oss << "\"op_mode\":\"" << g_ui_st.last_hmi_plc_case << "\",";
            oss << "\"cmd_fmt\":\"" << (g_ui_st.ui_mode==UiMode::Joint ? "joint" : "cart") << "\",";
            oss << "\"ts_ms\":" << (long long)std::chrono::duration_cast<std::chrono::milliseconds>(
                    std::chrono::system_clock::now().time_since_epoch()).count() << ",";
            oss << "\"ethercat_connected\":true,";
            oss << "\"camera_connected\":" << (g_ui_st.camera_connected ? "true" : "false") << ",";
            oss << "\"plc_connected\":" << (g_ui_st.plc_errno == 0 ? "true" : "false") << ",";
            oss << "\"q\":[";
            for (int i = 0; i < 6; ++i) oss << g_ui_st.q_meas[i] << (i == 5 ? "" : ",");
            oss << "],\"q_model\":[";
            for (int i = 0; i < 6; ++i) oss << g_ui_st.q_model[i] << (i == 5 ? "" : ",");
            oss << "],\"tcp\":[";
            for (int i = 0; i < 6; ++i) oss << g_ui_st.tool_pose[i] << (i == 5 ? "" : ",");
            oss << "],\"camera_pose\":[";
            for (int i = 0; i < 6; ++i) oss << g_ui_st.camera_pose[i] << (i == 5 ? "" : ",");
            oss << "],\"ec_status_word\":[";
            for (int i = 0; i < 6; ++i) oss << g_ui_st.ec_status_word[i] << (i == 5 ? "" : ",");
            oss << "],\"ec_mode_display\":[";
            for (int i = 0; i < 6; ++i) oss << g_ui_st.ec_mode_display[i] << (i == 5 ? "" : ",");
            oss << "],\"ec_error_code\":[";
            for (int i = 0; i < 6; ++i) oss << g_ui_st.ec_error_code[i] << (i == 5 ? "" : ",");
            oss << "],\"ec_following_error\":[";
            for (int i = 0; i < 6; ++i) oss << g_ui_st.ec_following_error[i] << (i == 5 ? "" : ",");
            oss << "],";
            oss << "\"src\":\"" << (g_ui_st.src==ControlSource::AutoPLC ? "auto" : "hmi") << "\",";
            oss << "\"hmi_motion_enabled\":" << (g_ui_st.hmi_motion_enabled ? "true" : "false") << ",";
            oss << "\"feedback_ready\":" << (g_ui_st.feedback_ready ? "true" : "false") << ",";
            oss << "\"motion_ready\":" << (g_ui_st.motion_ready ? "true" : "false") << ",";
            oss << "\"plc_mode\":" << g_ui_st.plc_mode << ",";
            oss << "\"plc_errno\":" << g_ui_st.plc_errno << ",";
            oss << "\"last_errno\":" << g_ui_st.last_errno << ",";
            oss << "\"speed_pct\":" << g_ui_st.speed_pct << ",";
            oss << "\"rtlog_enable\":" << (g_ui_st.rtlog_enable ? "true" : "false") << ",";
            oss << "\"rtlog_n\":" << g_ui_st.rtlog_n << ",";
            oss << "\"rtlog_path\":\"" << g_ui_st.rtlog_path << "\",";
            oss << "\"rtlog_label\":\"" << g_ui_st.rtlog_label << "\",";
            oss << "\"jog_active\":" << (g_ui_st.jog_active ? "true" : "false") << ",";
            oss << "\"jog_mode\":" << g_ui_st.jog_mode << ",";
            oss << "\"jog_sid_floor\":" << g_rt_jog_sid_floor.load(std::memory_order_relaxed) << ",";
            oss << "\"jog_sid_active\":" << g_rt_jog_sid_active.load(std::memory_order_relaxed) << ",";
            oss << "\"e_stop_latched\":" << (g_ui_st.e_stop_latched ? "true" : "false") << ",";
            oss << "\"ec_comm_fault_active\":" << (g_ui_st.ec_comm_fault_active ? "true" : "false") << ",";
            oss << "\"ec_fault_axis\":" << g_ui_st.ec_fault_axis << ",";
            oss << "\"ec_fault_cause\":" << g_ui_st.ec_fault_cause << ",";
            oss << "\"ec_fault_cause_text\":\"" << g_ui_st.ec_fault_cause_text << "\",";
            oss << "\"ec_fault_flags\":" << g_ui_st.ec_fault_flags << ",";
            oss << "\"ec_fault_hw_score\":" << g_ui_st.ec_fault_hw_score << ",";
            oss << "\"ec_fault_sw_score\":" << g_ui_st.ec_fault_sw_score << ",";
            oss << "\"ec_rt_lag_ns\":" << g_ui_st.ec_rt_lag_ns << ",";
            oss << "\"hmi_notice_seq\":" << g_ui_st.hmi_notice_seq << ",";
            oss << "\"hmi_notice\":\"" << JsonEscape(g_ui_st.hmi_notice) << "\",";
            if (std::isfinite(g_ui_st.jog_sigma))
                oss << "\"jog_sigma\":" << g_ui_st.jog_sigma;
            else
                oss << "\"jog_sigma\":null";
            oss << "}";
            res.set_content(oss.str(), "application/json; charset=utf-8");
        });

        svr.Post("/api/src", [](const httplib::Request& req, httplib::Response& res){
            const auto m = req.get_param_value("m");
            if (m == "auto") g_ui_cmd.src_req.store((int)ControlSource::AutoPLC, std::memory_order_relaxed);
            else if (m == "hmi") g_ui_cmd.src_req.store((int)ControlSource::HMI, std::memory_order_relaxed);
            else { res.status=400; res.set_content("bad m\n","text/plain"); return; }
            res.set_content("ok\n","text/plain");
        });

        svr.Post("/api/start", [](const httplib::Request&, httplib::Response& res){
            if (RejectIfMotionNotReady(res)) return;
            g_ui_cmd.start_req.store(1, std::memory_order_relaxed);
            res.set_content("ok\n", "text/plain");
        });
        svr.Post("/api/e_stop", [](const httplib::Request&, httplib::Response& res){
            g_e_stop_latched.store(true, std::memory_order_relaxed);
            g_motion_ready.store(false, std::memory_order_relaxed);
            g_hmi_motion_enabled.store(false, std::memory_order_relaxed);
            g_ui_cmd.stop_req.store(1, std::memory_order_relaxed);
            g_ui_cmd.jog_stop_req.store(1, std::memory_order_relaxed);
            res.set_content("e_stop_latched\n", "text/plain");
        });
        svr.Post("/api/e_stop_reset", [](const httplib::Request&, httplib::Response& res){
            g_e_stop_latched.store(false, std::memory_order_relaxed);
            res.set_content("e_stop_reset\n", "text/plain");
        });
        svr.Post("/api/hmi_stop", [](const httplib::Request&, httplib::Response& res){
            g_ui_cmd.stop_req.store(1, std::memory_order_relaxed);
            res.set_content("ok\n", "text/plain");
        });
        svr.Post("/api/hmi_base", [](const httplib::Request& req, httplib::Response& res){
            if (RejectIfMotionNotReady(res)) return;
            {
                std::lock_guard<std::mutex> lk(g_ui_st.m);
                // Reject while active/pending instead of accepting and later dropping in main-loop.
                if (g_ui_st.moving)
                {
                    res.status = 409;
                    res.set_content("motion_busy\n", "text/plain");
                    return;
                }
            }
            std::array<double,6> p{};
            if (!ParseCsv6(req.get_param_value("p"), p))
            {
                res.status = 400;
                res.set_content("bad p\n", "text/plain");
                return;
            }
            {
                std::lock_guard<std::mutex> lk(g_ui_cmd.m);
                g_ui_cmd.p_tgt = p;
            }
            g_ui_cmd.ui_mode_req.store((int)UiMode::Cartesian, std::memory_order_relaxed);
            g_ui_cmd.src_req.store((int)ControlSource::HMI, std::memory_order_relaxed);
            g_ui_cmd.start_req.store(1, std::memory_order_relaxed);
            g_ui_cmd.plc_case_value.store(102, std::memory_order_relaxed);
            g_ui_cmd.plc_case_req.store(1, std::memory_order_relaxed);
            res.set_content("ok\n", "text/plain");
        });
        svr.Post("/api/hmi_tool", [](const httplib::Request& req, httplib::Response& res){
            if (RejectIfMotionNotReady(res)) return;
            {
                std::lock_guard<std::mutex> lk(g_ui_st.m);
                if (g_ui_st.moving)
                {
                    res.status = 409;
                    res.set_content("motion_busy\n", "text/plain");
                    return;
                }
            }
            std::array<double,6> p{};
            if (!ParseCsv6(req.get_param_value("p"), p))
            {
                res.status = 400;
                res.set_content("bad p\n", "text/plain");
                return;
            }
            {
                std::lock_guard<std::mutex> lk(g_ui_cmd.m);
                g_ui_cmd.p_tgt = p;
            }
            g_ui_cmd.ui_mode_req.store((int)UiMode::Cartesian, std::memory_order_relaxed);
            g_ui_cmd.src_req.store((int)ControlSource::HMI, std::memory_order_relaxed);
            g_ui_cmd.start_req.store(1, std::memory_order_relaxed);
            g_ui_cmd.plc_case_value.store(103, std::memory_order_relaxed);
            g_ui_cmd.plc_case_req.store(1, std::memory_order_relaxed);
            res.set_content("ok\n", "text/plain");
        });
        svr.Post("/api/hmi_tcp_rotate", [](const httplib::Request& req, httplib::Response& res){
            if (RejectIfMotionNotReady(res)) return;
            {
                std::lock_guard<std::mutex> lk(g_ui_st.m);
                if (g_ui_st.moving)
                {
                    res.status = 409;
                    res.set_content("motion_busy\n", "text/plain");
                    return;
                }
            }
            std::array<double,6> p{};
            if (!ParseCsv6(req.get_param_value("p"), p))
            {
                res.status = 400;
                res.set_content("bad p\n", "text/plain");
                return;
            }
            // Backward-compatible alias: only RX/RY/RZ are consumed.
            p[0] = 0.0;
            p[1] = 0.0;
            p[2] = 0.0;
            {
                std::lock_guard<std::mutex> lk(g_ui_cmd.m);
                g_ui_cmd.p_tgt = p;
            }
            g_ui_cmd.ui_mode_req.store((int)UiMode::Cartesian, std::memory_order_relaxed);
            g_ui_cmd.src_req.store((int)ControlSource::HMI, std::memory_order_relaxed);
            g_ui_cmd.start_req.store(1, std::memory_order_relaxed);
            g_ui_cmd.plc_case_value.store(103, std::memory_order_relaxed);
            g_ui_cmd.plc_case_req.store(1, std::memory_order_relaxed);
            res.set_content("ok\n", "text/plain");
        });
        svr.Post("/api/hmi_handeye", [](const httplib::Request&, httplib::Response& res){
            if (RejectIfMotionNotReady(res)) return;
            if (g_handeye_active.load(std::memory_order_relaxed))
            {
                g_ui_cmd.handeye_record_req.store(1, std::memory_order_relaxed);
                g_ui_cmd.src_req.store((int)ControlSource::HMI, std::memory_order_relaxed);
                g_ui_cmd.start_req.store(1, std::memory_order_relaxed);
                g_ui_cmd.plc_case_value.store(400, std::memory_order_relaxed);
                g_ui_cmd.plc_case_req.store(1, std::memory_order_relaxed);
                res.set_content("record_queued\n", "text/plain");
                return;
            }
            g_ui_cmd.src_req.store((int)ControlSource::HMI, std::memory_order_relaxed);
            g_ui_cmd.start_req.store(1, std::memory_order_relaxed);
            g_ui_cmd.plc_case_value.store(400, std::memory_order_relaxed);
            g_ui_cmd.plc_case_req.store(1, std::memory_order_relaxed);
            res.set_content("ok\n", "text/plain");
        });
        svr.Post("/api/hmi_handeye_record", [](const httplib::Request&, httplib::Response& res){
            if (RejectIfEstop(res)) return;
            g_ui_cmd.handeye_record_req.store(1, std::memory_order_relaxed);
            res.set_content("queued\n", "text/plain");
        });
        svr.Post("/api/stop", [](const httplib::Request&, httplib::Response& res){
            g_ui_cmd.stop_req.store(1, std::memory_order_relaxed);
            res.set_content("ok\n", "text/plain");
        });
        svr.Post("/api/clear_fault", [](const httplib::Request&, httplib::Response& res){
            g_ui_cmd.clear_fault_req.store(1, std::memory_order_relaxed);
            res.set_content("ok\n", "text/plain");
        });

        svr.Post("/api/uimode", [](const httplib::Request& req, httplib::Response& res){
            const auto m = req.get_param_value("m");
            if (m == "joint") g_ui_cmd.ui_mode_req.store((int)UiMode::Joint, std::memory_order_relaxed);
            else if (m == "cart") g_ui_cmd.ui_mode_req.store((int)UiMode::Cartesian, std::memory_order_relaxed);
            else { res.status=400; res.set_content("bad m\n","text/plain"); return; }
            res.set_content("ok\n","text/plain");
        });

        svr.Post("/api/movej", [](const httplib::Request& req, httplib::Response& res){
            if (RejectIfMotionNotReady(res)) return;
            std::array<double,6> q{};
            if (!ParseCsv6(req.get_param_value("q"), q)) { res.status=400; res.set_content("bad q\n","text/plain"); return; }
            JointCmdSpace q_space = JointCmdSpace::Model;
            {
                const auto space_raw = req.get_param_value("space");
                if (!space_raw.empty())
                {
                    std::string space = space_raw;
                    std::transform(space.begin(), space.end(), space.begin(),
                                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
                    if (space == "model")
                        q_space = JointCmdSpace::Model;
                    else if (space == "hw")
                        q_space = JointCmdSpace::Hw;
                    else
                    {
                        res.status = 400;
                        res.set_content("bad space\n", "text/plain");
                        return;
                    }
                }
            }
            {
                std::lock_guard<std::mutex> lk(g_ui_cmd.m);
                g_ui_cmd.q_tgt = q;
                g_ui_cmd.q_tgt_space = q_space;
            }
            g_ui_cmd.movej_req.store(1, std::memory_order_relaxed);
            res.set_content("ok\n","text/plain");
        });

        svr.Post("/api/movel", [](const httplib::Request& req, httplib::Response& res){
            if (RejectIfMotionNotReady(res)) return;
            std::array<double,6> p{};
            if (!ParseCsv6(req.get_param_value("p"), p)) { res.status=400; res.set_content("bad p\n","text/plain"); return; }
            {
                std::lock_guard<std::mutex> lk(g_ui_cmd.m);
                g_ui_cmd.p_tgt = p;
            }
            g_ui_cmd.movel_req.store(1, std::memory_order_relaxed);
            res.set_content("ok\n","text/plain");
        });

        svr.Post("/api/debug_target", [](const httplib::Request& req, httplib::Response& res){
            if (RejectIfEstop(res)) return;
            const auto fmt = req.get_param_value("fmt");
            if (fmt == "joint")
            {
                std::array<double,6> q{};
                if (!ParseCsv6(req.get_param_value("q"), q)) { res.status=400; res.set_content("bad q\n","text/plain"); return; }
                JointCmdSpace q_space = JointCmdSpace::Model;
                {
                    const auto space_raw = req.get_param_value("space");
                    if (!space_raw.empty())
                    {
                        std::string space = space_raw;
                        std::transform(space.begin(), space.end(), space.begin(),
                                       [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
                        if (space == "model")
                            q_space = JointCmdSpace::Model;
                        else if (space == "hw")
                            q_space = JointCmdSpace::Hw;
                        else
                        {
                            res.status = 400;
                            res.set_content("bad space\n", "text/plain");
                            return;
                        }
                    }
                }
                {
                    std::lock_guard<std::mutex> lk(g_ui_cmd.m);
                    g_ui_cmd.q_tgt = q;
                    g_ui_cmd.q_tgt_space = q_space;
                }
                g_ui_cmd.ui_mode_req.store((int)UiMode::Joint, std::memory_order_relaxed);
                res.set_content("ok\n","text/plain");
                return;
            }
            if (fmt == "base")
            {
                std::array<double,6> p{};
                if (!ParseCsv6(req.get_param_value("p"), p)) { res.status=400; res.set_content("bad p\n","text/plain"); return; }
                {
                    std::lock_guard<std::mutex> lk(g_ui_cmd.m);
                    g_ui_cmd.p_tgt = p;
                }
                g_ui_cmd.ui_mode_req.store((int)UiMode::Cartesian, std::memory_order_relaxed);
                res.set_content("ok\n","text/plain");
                return;
            }
            res.status = 400;
            res.set_content("bad fmt\n", "text/plain");
        });

        svr.Post("/api/plc", [](const httplib::Request& req, httplib::Response& res){
            if (RejectIfEstop(res)) return;
            const auto cmd_str = req.get_param_value("cmd");
            char* p = nullptr;
            const long v = std::strtol(cmd_str.c_str(), &p, 10);
            if (p == cmd_str.c_str()) { res.status=400; res.set_content("bad cmd\n","text/plain"); return; }
            // Non-idle PLC cases require runtime feedback/process readiness.
            if (v != 0 && !g_motion_ready.load(std::memory_order_relaxed))
            {
                res.status = 409;
                res.set_content("motion_not_ready\n", "text/plain");
                return;
            }
            g_ui_cmd.plc_case_value.store((int)v, std::memory_order_relaxed);
            g_ui_cmd.plc_case_req.store(1, std::memory_order_relaxed);
            res.set_content("ok\n","text/plain");
        });

        svr.Post("/api/rtlog", [](const httplib::Request& req, httplib::Response& res){
            const auto op = req.get_param_value("op");
            if (op == "start") g_ui_cmd.rtlog_start_req.store(1, std::memory_order_relaxed);
            else if (op == "stop") g_ui_cmd.rtlog_stop_req.store(1, std::memory_order_relaxed);
            else if (op == "dump") g_ui_cmd.rtlog_dump_req.store(1, std::memory_order_relaxed);
            else { res.status=400; res.set_content("bad op\n","text/plain"); return; }
            res.set_content("ok\n","text/plain");
        });

        svr.Post("/api/jog_joint_start", [](const httplib::Request& req, httplib::Response& res){
            if (RejectIfJogNotArmed(res)) return;
            std::array<double,6> v{};
            const std::string v_raw = req.get_param_value("v");
            if (!ParseCsv6(v_raw, v)) {
                res.status = 400;
                res.set_content("bad v\n", "text/plain");
                return;
            }
            uint64_t sid = 0;
            const std::string sid_raw = req.get_param_value("sid");
            if (!sid_raw.empty())
            {
                if (!ParseUint64Strict(sid_raw, &sid))
                {
                    res.status = 400;
                    res.set_content("bad sid\n", "text/plain");
                    return;
                }
            }
            else
            {
                // Backward-compatible fallback when old frontend does not provide sid.
                sid = g_rt_jog_sid_floor.load(std::memory_order_relaxed);
            }
            const uint64_t sid_floor = g_rt_jog_sid_floor.load(std::memory_order_relaxed);
            if (sid < sid_floor)
            {
                res.status = 409;
                res.set_content("stale_sid\n", "text/plain");
                return;
            }
            {
                uint64_t sid_active = g_rt_jog_sid_active.load(std::memory_order_relaxed);
                while (sid > sid_active &&
                       !g_rt_jog_sid_active.compare_exchange_weak(
                           sid_active,
                           sid,
                           std::memory_order_relaxed,
                           std::memory_order_relaxed))
                {
                }
            }
            JointCmdSpace q_space = JointCmdSpace::Model;
            const std::string space_raw = req.get_param_value("space");
            if (!space_raw.empty())
            {
                std::string space = space_raw;
                std::transform(space.begin(), space.end(), space.begin(),
                               [](unsigned char c){ return static_cast<char>(std::tolower(c)); });
                if (space == "model")
                    q_space = JointCmdSpace::Model;
                else if (space == "hw")
                    q_space = JointCmdSpace::Hw;
                else
                {
                    res.status = 400;
                    res.set_content("bad space\n", "text/plain");
                    return;
                }
            }
            {
                std::lock_guard<std::mutex> lk(g_ui_cmd.m);
                g_ui_cmd.jog_joint_vel = v;
                g_ui_cmd.jog_joint_space = q_space;
            }
            g_ui_cmd.src_req.store((int)ControlSource::HMI, std::memory_order_relaxed);
            g_ui_cmd.jog_joint_start_req.store(1, std::memory_order_relaxed);
            res.set_content("ok\n", "text/plain");
        });

        svr.Post("/api/jog_cart_start", [](const httplib::Request& req, httplib::Response& res){
            if (RejectIfJogNotArmed(res)) return;
            std::array<double,6> twist{};
            std::string raw = req.get_param_value("twist");
            if (raw.empty())
                raw = req.get_param_value("v");
            if (!ParseCsv6(raw, twist)) {
                res.status = 400;
                res.set_content("bad twist\n", "text/plain");
                return;
            }
            uint64_t sid = 0;
            const std::string sid_raw = req.get_param_value("sid");
            if (!sid_raw.empty())
            {
                if (!ParseUint64Strict(sid_raw, &sid))
                {
                    res.status = 400;
                    res.set_content("bad sid\n", "text/plain");
                    return;
                }
            }
            else
            {
                sid = g_rt_jog_sid_floor.load(std::memory_order_relaxed);
            }
            const uint64_t sid_floor = g_rt_jog_sid_floor.load(std::memory_order_relaxed);
            if (sid < sid_floor)
            {
                res.status = 409;
                res.set_content("stale_sid\n", "text/plain");
                return;
            }
            {
                uint64_t sid_active = g_rt_jog_sid_active.load(std::memory_order_relaxed);
                while (sid > sid_active &&
                       !g_rt_jog_sid_active.compare_exchange_weak(
                           sid_active,
                           sid,
                           std::memory_order_relaxed,
                           std::memory_order_relaxed))
                {
                }
            }
            {
                std::lock_guard<std::mutex> lk(g_ui_cmd.m);
                g_ui_cmd.jog_cart_twist = twist;
            }
            g_ui_cmd.src_req.store((int)ControlSource::HMI, std::memory_order_relaxed);
            g_ui_cmd.jog_cart_start_req.store(1, std::memory_order_relaxed);
            res.set_content("ok\n", "text/plain");
        });

        svr.Post("/api/jog_stop", [](const httplib::Request& req, httplib::Response& res){
            const std::string sid_raw = req.get_param_value("sid");
            bool should_stop = true;
            if (!sid_raw.empty())
            {
                uint64_t sid = 0;
                if (!ParseUint64Strict(sid_raw, &sid))
                {
                    res.status = 400;
                    res.set_content("bad sid\n", "text/plain");
                    return;
                }
                const uint64_t sid_active = g_rt_jog_sid_active.load(std::memory_order_relaxed);
                // Ignore stale stop from an older session; it must not interrupt current hold-to-jog.
                if (sid_active > 0 && sid < sid_active)
                {
                    should_stop = false;
                    std::cout << "[hmi:jog] ignore stale stop sid=" << sid
                              << " active_sid=" << sid_active << "\n";
                }
                uint64_t target = (sid == std::numeric_limits<uint64_t>::max()) ? sid : (sid + 1);
                uint64_t floor_old = g_rt_jog_sid_floor.load(std::memory_order_relaxed);
                while (target > floor_old &&
                       !g_rt_jog_sid_floor.compare_exchange_weak(
                           floor_old,
                           target,
                           std::memory_order_relaxed,
                           std::memory_order_relaxed))
                {
                }
                if (should_stop && sid_active == sid)
                    g_rt_jog_sid_active.store(0, std::memory_order_relaxed);
            }
            else
            {
                g_rt_jog_sid_floor.fetch_add(1, std::memory_order_relaxed);
                g_rt_jog_sid_active.store(0, std::memory_order_relaxed);
            }
            if (should_stop)
            {
                g_ui_cmd.jog_joint_start_req.store(0, std::memory_order_relaxed);
                g_ui_cmd.jog_cart_start_req.store(0, std::memory_order_relaxed);
                g_ui_cmd.jog_stop_req.store(1, std::memory_order_relaxed);
            }
            res.set_content("ok\n", "text/plain");
        });

        svr.Post("/api/speed_pct", [](const httplib::Request& req, httplib::Response& res){
            const auto pct_str = req.get_param_value("v");
            char* p = nullptr;
            const long pct = std::strtol(pct_str.c_str(), &p, 10);
            if (p == pct_str.c_str()) { res.status=400; res.set_content("bad v\n","text/plain"); return; }
            g_ui_cmd.speed_pct_req.store((int)std::clamp<long>(pct, kSpeedPctUiMin, 100), std::memory_order_relaxed);
            res.set_content("ok\n","text/plain");
        });

        std::cout << "[HMI] Listening on 0.0.0.0:" << port << " (open http://127.0.0.1:" << port << "/)\n";
        svr.listen("0.0.0.0", port); });
}
struct Pose6Pub
{
    Eigen::Matrix<double, 6, 1> buf[2];
    std::atomic<int> idx{0};
    std::atomic<bool> valid{false};
    std::atomic<uint64_t> seq{0};

    void publish(const Eigen::Matrix<double, 6, 1> &pose)
    {
        int w = 1 - idx.load(std::memory_order_relaxed);
        buf[w] = pose;
        seq.fetch_add(1, std::memory_order_relaxed);
        valid.store(true, std::memory_order_release);
        idx.store(w, std::memory_order_release);
    }

    bool try_read(Eigen::Matrix<double, 6, 1> &out) const
    {
        if (!valid.load(std::memory_order_acquire))
            return false;
        int r = idx.load(std::memory_order_acquire);
        out = buf[r];
        return true;
    }
};

static Pose6Pub g_recognise_pose_pub;

// ========== 实时线程设置（SCHED_FIFO + 锁页 + 绑核） ==========
static int getenv_int_sched(const char* key, int defv)
{
    const char* value = std::getenv(key);
    if (!value || !*value)
        return defv;
    try
    {
        return std::stoi(std::string(value));
    }
    catch (...)
    {
        return defv;
    }
}

static int clamp_cpu_index_sched(int cpu_index)
{
    unsigned hc = std::thread::hardware_concurrency();
    if (hc == 0)
        hc = 1;
    if (cpu_index < 0)
        cpu_index = 0;
    if (cpu_index >= (int)hc)
        cpu_index = (int)hc - 1;
    if (cpu_index >= CPU_SETSIZE)
        cpu_index = CPU_SETSIZE - 1;
    return cpu_index;
}

static int pick_background_cpu_sched(int env_cpu, int ecat_cpu, int ctrl_cpu)
{
    unsigned hc = std::thread::hardware_concurrency();
    if (hc == 0)
        hc = 1;
    if (env_cpu >= 0)
        return clamp_cpu_index_sched(env_cpu);
    for (int cpu = 0; cpu < (int)hc; ++cpu)
    {
        if (cpu != ecat_cpu && cpu != ctrl_cpu)
            return cpu;
    }
    return 0;
}

static void set_realtime_for_current_thread(int fifo_priority, int cpu_index)
{
    // 锁住内存，避免缺页抖动
    if (mlockall(MCL_CURRENT | MCL_FUTURE) != 0)
        OutPut_Error_Log("main: mlockall failed (need CAP_IPC_LOCK or root).");

    // 进程 nice
    if (setpriority(PRIO_PROCESS, 0, -19) != 0)
        OutPut_Error_Log("main: setpriority failed (need CAP_SYS_NICE or root).");

    // 线程实时调度
    sched_param sp;
    sp.sched_priority = fifo_priority;
    if (pthread_setschedparam(pthread_self(), SCHED_FIFO, &sp) != 0) // 0110
        OutPut_Error_Log("main: pthread_setschedparam(SCHED_FIFO) failed (need CAP_SYS_NICE or root).");

    // 绑核（可选）
    cpu_set_t cpuset;
    CPU_ZERO(&cpuset);
    cpu_index = clamp_cpu_index_sched(cpu_index);
    CPU_SET(cpu_index, &cpuset);
    if (pthread_setaffinity_np(pthread_self(), sizeof(cpu_set_t), &cpuset) != 0)
        OutPut_Error_Log("main: pthread_setaffinity_np failed.");
}
// ========== 后台线程设置（降低优先级 + 绑核，尽量避免与实时线程竞争） ==========
static void set_background_for_current_thread(int nice_value, int cpu_index)
{
    // 背景线程不要锁页/不要上实时调度

    // 进程/线程 nice（需要权限时失败也无所谓）
    (void)setpriority(PRIO_PROCESS, 0, nice_value);

    const int ecat_cpu = clamp_cpu_index_sched(
        getenv_int_sched("ECAT_RT_CPU", (int)std::max(1u, std::thread::hardware_concurrency()) - 1));
    const int ctrl_cpu_default = ((int)std::max(1u, std::thread::hardware_concurrency()) >= 2)
                                     ? (int)std::thread::hardware_concurrency() - 2
                                     : 0;
    const int ctrl_cpu = clamp_cpu_index_sched(
        getenv_int_sched("ROBOT_CTRL_RT_CPU", ctrl_cpu_default));
    const int bg_cpu_env = getenv_int_sched("ROBOT_BG_CPU", -1);
    cpu_index = pick_background_cpu_sched((cpu_index >= 0) ? cpu_index : bg_cpu_env,
                                          ecat_cpu,
                                          ctrl_cpu);

    cpu_set_t cpuset;
    CPU_ZERO(&cpuset);
    CPU_SET(cpu_index, &cpuset);
    (void)pthread_setaffinity_np(pthread_self(), sizeof(cpu_set_t), &cpuset);
}

// ========== 视觉识别结果：单槽 mailbox（只保留最新结果，避免堆积与锁竞争） ==========
struct VisionResult
{
    bool valid{false};
    uint64_t seq{0};
    uint64_t t_ms{0};
    std::vector<YOLODetectResult> det;
    std::shared_ptr<cv::Mat> rgb;
    std::shared_ptr<cv::Mat> depth;
};

class VisionMailbox
{
public:
    void publish(VisionResult &&vr)
    {
        std::lock_guard<std::mutex> lk(m_);
        last_ = std::move(vr);
    }

    // 只取“更新过”的结果；无更新返回 false
    bool try_consume_new(uint64_t &last_seq, VisionResult &out)
    {
        std::lock_guard<std::mutex> lk(m_);
        if (!last_.valid)
            return false;
        if (last_.seq <= last_seq)
            return false;
        out = last_;
        last_seq = last_.seq;
        return true;
    }

    void reset()
    {
        std::lock_guard<std::mutex> lk(m_);
        last_ = VisionResult{};
    }

private:
    std::mutex m_;
    VisionResult last_;
};

static inline uint64_t now_ms()
{
    using namespace std::chrono;
    return (uint64_t)duration_cast<milliseconds>(steady_clock::now().time_since_epoch()).count();
}

// ========== 视觉触发信号（无锁）：主线程发起一次识别请求，视觉线程完成后自动清零 ==========
static std::atomic<bool> g_vision_request{false};

// ========== 视觉线程：不依赖 PLC mode，仅在收到 g_vision_request 时进行识别并发布到 mailbox ==========
static void vision_loop_bg(VisionMailbox *mbox, std::string model_path, int active_mode, int stable_need = 3)
{
    // 视觉线程必须是“后台线程”：低优先级 + 尽量独占核。
    // 注意：这里不要设置 SCHED_FIFO，不要 mlockall，避免与实时线程争抢。
    set_background_for_current_thread(/*nice=*/10, /*cpu_index=*/-1);

    try
    {
        // 相机/推理对象只在本线程使用，避免线程安全问题
        LuminWaveD3CRGBD camera;
        camera.StartStream();

        // 你的 YOLO 检测器：按你原工程写法构造。
        // 注意：此对象只在视觉线程内使用，避免任何与实时线程的锁/资源竞争。
        OnnxRuntimeYOLO circle_detector(
            model_path,
            std::vector<std::string>{"circle"},
            /*confidence_threshold=*/0.1,
            /*IoU_threshold=*/0.1,
            /*CUDA_use_flag=*/false);

        std::cout << "[VISION] thread started. active_mode=" << active_mode
                  << " stable_need=" << stable_need << std::endl;

        int stable_cnt = 0;
        uint64_t seq = 0;

        // 控制最大刷新率，避免吃满 CPU（推理本身就可能较重）
        const auto idle_sleep = std::chrono::milliseconds(20);
        const auto work_sleep = std::chrono::milliseconds(5);

        // debug节流：每1s最多打印一次（不会影响实时线程，因为这是后台线程）
        auto last_dbg = std::chrono::steady_clock::now();

        while (!g_stop_requested.load(std::memory_order_relaxed))
        {

            cv::Mat rgb_image, depth_image;

            // 注意：原工程中 Get_Image 可能是 void 返回值；这里用 empty() 做健壮性检查。
            camera.Get_Image(rgb_image, depth_image);
            // cv::imshow("RGB Image", rgb_image);
            // cv::waitKey(1);
            if (rgb_image.empty() || depth_image.empty())
            {
                stable_cnt = 0;
                std::this_thread::sleep_for(idle_sleep);
                continue;
            }

            // 重要：确保只有该线程调用它，避免并发不安全
            std::vector<YOLODetectResult> det = circle_detector.Detect(rgb_image);

            if (det.size() == 3)
                stable_cnt++;
            else
                stable_cnt = 0;

            // 低频debug：帮助你确认“确实在识别、det.size是多少”
            auto now = std::chrono::steady_clock::now();
            if (now - last_dbg > std::chrono::seconds(1))
            {
                std::cout << "[VISION] running... det=" << det.size()
                          << " stable=" << stable_cnt << std::endl;
                last_dbg = now;
            }

            // 连续 stable_need 帧稳定检测到 3 个圆才发布（抗抖动）
            if (stable_cnt >= stable_need)
            {
                VisionResult vr;
                vr.valid = true;
                vr.seq = ++seq;
                vr.t_ms = now_ms();
                vr.det = std::move(det);
                vr.rgb = std::make_shared<cv::Mat>(rgb_image.clone());
                vr.depth = std::make_shared<cv::Mat>(depth_image.clone());

                mbox->publish(std::move(vr));
                std::cout << "[VISION] publish seq=" << seq << std::endl;
                stable_cnt = 0;
            }

            std::this_thread::sleep_for(work_sleep);
        }
        // camera.StopStream();
    }
    catch (const std::exception &e)
    {
        std::cerr << "[VISION] exception: " << e.what() << std::endl;
        g_stop_requested.store(true);
    }
    catch (...)
    {
        std::cerr << "[VISION] unknown exception" << std::endl;
        g_stop_requested.store(true);
    }
}

struct VisionDepthStats
{
    double valid_ratio{0.0};
    double z_median{0.0};
    int valid_count{0};
};

struct VisionPoseDebugMetrics
{
    bool valid{false};
    bool raw_depth_valid{false};
    double z_out{0.0};
    double z_cam{0.0};
    double dist_cam{0.0};
    double raw_depth_m{0.0};
    double dz_cam_minus_raw{0.0};
    cv::Point sample_pixel{-1, -1};
};

struct VisionRuntimeState
{
    int frame_id{0};
    std::vector<Eigen::VectorXd> pose_history;
    std::vector<YOLODetectResult> cached_yolo_results;
    std::vector<cv::Rect> cached_roi;
    Eigen::VectorXd latest_pose;
    bool latest_pose_valid{false};
    VisionPoseDebugMetrics latest_pose_metrics;
    VisionDepthStats last_depth_stats;
    std::string last_pose_fail_reason{"pose not solved yet"};
    std::chrono::steady_clock::time_point last_log_time{std::chrono::steady_clock::now()};
};

static VisionDepthStats ComputeVisionDepthStats(const cv::Mat& depth)
{
    VisionDepthStats s;
    if (depth.empty() || depth.type() != CV_16UC1)
        return s;

    std::vector<uint16_t> values;
    values.reserve(static_cast<size_t>(depth.rows) * static_cast<size_t>(depth.cols) / 16);
    for (int y = 0; y < depth.rows; y += 4)
    {
        const uint16_t* row = depth.ptr<uint16_t>(y);
        for (int x = 0; x < depth.cols; x += 4)
        {
            if (row[x] > 0)
                values.push_back(row[x]);
        }
    }

    const int sampled = (depth.rows / 4) * (depth.cols / 4);
    s.valid_count = static_cast<int>(values.size());
    if (sampled > 0)
        s.valid_ratio = static_cast<double>(s.valid_count) / static_cast<double>(sampled);

    if (!values.empty())
    {
        std::nth_element(values.begin(), values.begin() + values.size() / 2, values.end());
        s.z_median = static_cast<double>(values[values.size() / 2]) / 1000.0;
    }
    return s;
}

static uint16_t VisionMedianDepthMmPatch(const cv::Mat& depth, int u, int v, int half_window = 2)
{
    if (depth.empty() || depth.type() != CV_16UC1)
        return 0;
    if (u < 0 || u >= depth.cols || v < 0 || v >= depth.rows)
        return 0;

    const int x0 = std::max(0, u - half_window);
    const int x1 = std::min(depth.cols - 1, u + half_window);
    const int y0 = std::max(0, v - half_window);
    const int y1 = std::min(depth.rows - 1, v + half_window);

    std::vector<uint16_t> values;
    values.reserve(static_cast<size_t>(x1 - x0 + 1) * static_cast<size_t>(y1 - y0 + 1));
    for (int y = y0; y <= y1; ++y)
    {
        const uint16_t* row = depth.ptr<uint16_t>(y);
        for (int x = x0; x <= x1; ++x)
        {
            if (row[x] > 0)
                values.push_back(row[x]);
        }
    }

    if (values.empty())
        return 0;
    std::nth_element(values.begin(), values.begin() + values.size() / 2, values.end());
    return values[values.size() / 2];
}

static VisionPoseDebugMetrics BuildVisionPoseDebugMetrics(const Eigen::VectorXd& pose_ext,
                                                          const cv::Mat& depth,
                                                          const Eigen::Matrix4d& k_intrinsic,
                                                          const Eigen::Matrix4d& k_extrinsic)
{
    VisionPoseDebugMetrics m;
    if (pose_ext.size() < 6)
        return m;

    m.z_out = pose_ext(2);
    const Eigen::Matrix4d t_ext_obj = Pose_To_Rotation_Matrix(RotationRepresentationType::fixed_angle_xyz, pose_ext);
    const Eigen::Matrix4d t_cam_obj = k_extrinsic * t_ext_obj;
    const Eigen::Vector3d p_cam = t_cam_obj.block<3, 1>(0, 3);

    m.z_cam = p_cam(2);
    m.dist_cam = p_cam.norm();
    m.valid = std::isfinite(m.z_cam) && std::isfinite(m.dist_cam);

    if (!m.valid || !(m.z_cam > 1e-6))
        return m;

    const double fx = k_intrinsic(0, 0);
    const double fy = k_intrinsic(1, 1);
    const double cx = k_intrinsic(0, 2);
    const double cy = k_intrinsic(1, 2);
    const int u = static_cast<int>(std::lround(fx * (p_cam(0) / p_cam(2)) + cx));
    const int v = static_cast<int>(std::lround(fy * (p_cam(1) / p_cam(2)) + cy));
    m.sample_pixel = cv::Point(u, v);

    const uint16_t raw_mm = VisionMedianDepthMmPatch(depth, u, v, 3);
    if (raw_mm > 0)
    {
        m.raw_depth_m = static_cast<double>(raw_mm) / 1000.0;
        m.raw_depth_valid = true;
        m.dz_cam_minus_raw = m.z_cam - m.raw_depth_m;
    }
    return m;
}

static Eigen::VectorXd SmoothVisionPose(const Eigen::VectorXd& current_pose,
                                        std::vector<Eigen::VectorXd>& history,
                                        size_t max_history = 8)
{
    history.push_back(current_pose);
    if (history.size() > max_history)
        history.erase(history.begin());

    Eigen::VectorXd smoothed = Eigen::VectorXd::Zero(current_pose.size());
    for (const auto& pose : history)
        smoothed += pose;
    smoothed /= static_cast<double>(history.size());
    return smoothed;
}

static bool TrySolveVisionPoseOnce(LuminWaveD3CRGBD* camera,
                                   OnnxRuntimeYOLO* detector,
                                   ShapeRecognition* shape_recognition,
                                   const Eigen::Matrix4d& k_intrinsic,
                                   const Eigen::Matrix4d& k_extrinsic,
                                   VisionRuntimeState* state,
                                   Eigen::VectorXd* pose_out,
                                   std::string* reason_out)
{
    if (!camera || !detector || !shape_recognition || !state || !pose_out)
    {
        if (reason_out)
            *reason_out = "invalid vision pipeline pointer";
        return false;
    }

    cv::Mat rgb;
    cv::Mat depth;
    camera->Get_Image(rgb, depth);
    if (rgb.empty() || depth.empty())
    {
        {
            std::lock_guard<std::mutex> lk(g_ui_st.m);
            g_ui_st.camera_connected = false;
        }
        if (reason_out)
            *reason_out = "camera frame is empty";
        return false;
    }
    PublishHmiCameraFrame(rgb);

    constexpr int kYoloInterval = 3;
    constexpr int kPoseInterval = 2;
    constexpr int kMaxDetections = 6;
    constexpr std::size_t kRequiredCircleCount = 3;
    constexpr int kLogIntervalMs = 500;

    if ((state->frame_id % kYoloInterval == 0) || state->cached_roi.empty())
    {
        cv::Mat detect_frame = rgb.clone();
        state->cached_yolo_results = detector->Detect(detect_frame);
        std::sort(state->cached_yolo_results.begin(), state->cached_yolo_results.end(),
                  [](const YOLODetectResult& a, const YOLODetectResult& b) {
                      return a.confidence > b.confidence;
                  });
        if (state->cached_yolo_results.size() > kMaxDetections)
            state->cached_yolo_results.resize(kMaxDetections);

        state->cached_roi.clear();
        state->cached_roi.reserve(state->cached_yolo_results.size());
        for (const auto& result : state->cached_yolo_results)
            state->cached_roi.push_back(result.box);
    }

    if (state->frame_id % kPoseInterval == 0)
    {
        state->last_depth_stats = ComputeVisionDepthStats(depth);
        state->latest_pose_valid = false;
        state->latest_pose_metrics = VisionPoseDebugMetrics{};

        if (state->cached_roi.size() < kRequiredCircleCount)
        {
            state->last_pose_fail_reason =
                "need >=3 yolo boxes, got " + std::to_string(state->cached_roi.size());
        }
        else
        {
            Eigen::VectorXd raw_pose;
            bool solved = false;
            const std::size_t roi_count = state->cached_roi.size();
            for (std::size_t i = 0; i + 2 < roi_count && !solved; ++i)
            {
                for (std::size_t j = i + 1; j + 1 < roi_count && !solved; ++j)
                {
                    for (std::size_t k = j + 1; k < roi_count; ++k)
                    {
                        std::vector<cv::Rect> roi_candidate{
                            state->cached_roi[i], state->cached_roi[j], state->cached_roi[k]};
                        raw_pose = shape_recognition->Calculate_Pose_Through_Three_Circle(
                            RotationRepresentationType::fixed_angle_xyz, rgb, roi_candidate, depth);
                        if (raw_pose.size() == 6 && raw_pose.allFinite())
                        {
                            solved = true;
                            if (roi_count > kRequiredCircleCount)
                            {
                                std::ostringstream oss;
                                oss << "pose from roi_combo=(" << i << "," << j << "," << k
                                    << ")/" << roi_count;
                                state->last_pose_fail_reason = oss.str();
                            }
                            else
                            {
                                state->last_pose_fail_reason.clear();
                            }
                            break;
                        }
                    }
                }
            }

            if (solved)
            {
                state->latest_pose = SmoothVisionPose(raw_pose, state->pose_history, 8);
                state->latest_pose_valid = true;
                state->latest_pose_metrics = BuildVisionPoseDebugMetrics(
                    state->latest_pose, depth, k_intrinsic, k_extrinsic);
            }
            else
            {
                state->last_pose_fail_reason =
                    "pose solve failed with " + std::to_string(state->cached_roi.size()) + " yolo boxes";
            }
        }
    }

    const auto now = std::chrono::steady_clock::now();
    if (std::chrono::duration_cast<std::chrono::milliseconds>(now - state->last_log_time).count() >= kLogIntervalMs)
    {
        if (state->latest_pose_valid)
        {
            std::cout << std::fixed << std::setprecision(5)
                      << "[VISION] 6D pose [x y z rx ry rz] = ["
                      << state->latest_pose(0) << ", " << state->latest_pose(1) << ", " << state->latest_pose(2) << ", "
                      << state->latest_pose(3) << ", " << state->latest_pose(4) << ", " << state->latest_pose(5) << "]"
                      << " | yolo boxes=" << state->cached_roi.size();
            if (state->latest_pose_metrics.valid)
            {
                std::cout << std::fixed << std::setprecision(3)
                          << " | z_out=" << state->latest_pose_metrics.z_out
                          << " z_cam=" << state->latest_pose_metrics.z_cam
                          << " dist_cam=" << state->latest_pose_metrics.dist_cam;
                if (state->latest_pose_metrics.raw_depth_valid)
                    std::cout << " raw_depth=" << state->latest_pose_metrics.raw_depth_m
                              << " dz=" << state->latest_pose_metrics.dz_cam_minus_raw;
                else
                    std::cout << " raw_depth=NA";
            }
            std::cout << std::endl;
        }
        else
        {
            std::cout << std::fixed << std::setprecision(3)
                      << "[VISION] pose solve failed, yolo boxes=" << state->cached_roi.size()
                      << ", depth_valid_ratio=" << state->last_depth_stats.valid_ratio
                      << ", depth_z_med=" << state->last_depth_stats.z_median << "m"
                      << ", reason=" << (state->last_pose_fail_reason.empty() ? "unknown" : state->last_pose_fail_reason)
                      << std::endl;
        }
        state->last_log_time = now;
    }

    ++state->frame_id;

    if (!state->latest_pose_valid)
    {
        if (reason_out)
            *reason_out = state->last_pose_fail_reason.empty() ? "pose solve failed" : state->last_pose_fail_reason;
        return false;
    }

    if (state->latest_pose_metrics.valid && state->latest_pose_metrics.raw_depth_valid &&
        std::abs(state->latest_pose_metrics.dz_cam_minus_raw) > 0.20)
    {
        if (reason_out)
        {
            std::ostringstream oss;
            oss << "depth consistency rejected: dz=" << state->latest_pose_metrics.dz_cam_minus_raw;
            *reason_out = oss.str();
        }
        return false;
    }

    *pose_out = state->latest_pose;
    {
        std::lock_guard<std::mutex> lk(g_ui_st.m);
        // Publish object pose in TOOL frame for HMI display.
        for (int i = 0; i < 6; ++i)
            g_ui_st.camera_pose[i] = (state->latest_pose.size() == 6 ? state->latest_pose[i] : 0.0);
    }
    return true;
}
// ========== 8ms 位置控制循环 ==========
struct ControlContext
{
    EtherCATMaster *ec{nullptr};
    RobotArm *arm{nullptr};
};

static void keyboard_abort_loop(ControlContext ctx)
{
    if (!EnvBoolEnabled("ROBOT_KEYBOARD_ABORT", false))
    {
        std::cerr << "[safety] keyboard abort disabled; set ROBOT_KEYBOARD_ABORT=1 to enable." << std::endl;
        return;
    }
    if (!isatty(STDIN_FILENO))
    {
        std::cerr << "[safety] stdin is not a tty; keyboard abort disabled." << std::endl;
        return;
    }

    termios old_attr{};
    if (tcgetattr(STDIN_FILENO, &old_attr) != 0)
    {
        std::cerr << "[safety] tcgetattr failed; keyboard abort disabled." << std::endl;
        return;
    }

    termios raw_attr = old_attr;
    raw_attr.c_lflag &= static_cast<unsigned int>(~(ICANON | ECHO));
    raw_attr.c_cc[VMIN] = 0;
    raw_attr.c_cc[VTIME] = 0;
    if (tcsetattr(STDIN_FILENO, TCSANOW, &raw_attr) != 0)
    {
        std::cerr << "[safety] tcsetattr failed; keyboard abort disabled." << std::endl;
        return;
    }
    // Flush residual tty input (e.g. sudo password Enter) to avoid false immediate e-stop.
    tcflush(STDIN_FILENO, TCIFLUSH);

    auto restore_terminal = [&]() {
        tcsetattr(STDIN_FILENO, TCSANOW, &old_attr);
    };

    std::cerr << "[safety] keyboard abort armed; press any key to stop robot motion." << std::endl;
    const auto arm_after = std::chrono::steady_clock::now() + std::chrono::milliseconds(1200);

    while (!g_stop_requested.load(std::memory_order_relaxed))
    {
        fd_set rfds;
        FD_ZERO(&rfds);
        FD_SET(STDIN_FILENO, &rfds);
        timeval tv{};
        tv.tv_sec = 0;
        tv.tv_usec = 100000;
        const int sel = select(STDIN_FILENO + 1, &rfds, nullptr, nullptr, &tv);
        if (sel <= 0 || !FD_ISSET(STDIN_FILENO, &rfds))
            continue;

        char buf[32];
        const ssize_t nread = ::read(STDIN_FILENO, buf, sizeof(buf));
        if (nread <= 0)
            continue;
        if (std::chrono::steady_clock::now() < arm_after)
            continue;

        std::cerr << "[safety] keyboard input detected; stopping robot." << std::endl;
        if (ctx.arm != nullptr)
        {
            ctx.arm->Request_Stop_RT();
            ctx.arm->Stop_Motion();
        }
        g_e_stop_latched.store(true, std::memory_order_relaxed);
    }

    restore_terminal();
}

static void control_loop_rt(ControlContext ctx)
{
    // 建议把控制线程设置为高优先级
    unsigned hc = std::thread::hardware_concurrency();
    if (hc == 0)
        hc = 1;
    const int ecat_cpu = clamp_cpu_index_sched(getenv_int_sched("ECAT_RT_CPU", (int)hc - 1));
    int cpu = getenv_int_sched("ROBOT_CTRL_RT_CPU", (hc >= 2) ? (int)hc - 2 : 0);
    cpu = clamp_cpu_index_sched(cpu);
    if ((int)hc > 1 && cpu == ecat_cpu)
    {
        // 避免控制 RT 与 EtherCAT RT 抢同一核心
        cpu = (cpu == 0) ? 1 : (cpu - 1);
    }
    set_realtime_for_current_thread(45, cpu);
    static std::atomic<bool> rt_affinity_logged{false};
    if (!rt_affinity_logged.exchange(true, std::memory_order_relaxed))
    {
        std::cout << "[RT control] cpu_affinity=" << cpu
                  << " ecat_cpu=" << ecat_cpu << "\n";
    }

    const double dt = 0.008; // 控制周期 8ms
    // ===== Industrial RT safety monitors (no allocations / no locks) =====
    auto getenv_double_rt = [](const char* k, double defv)->double {
        const char* v = std::getenv(k);
        if (!v || !*v) return defv;
        try { return std::stod(std::string(v)); } catch (...) { return defv; }
    };
    auto getenv_int_rt = [](const char* k, int defv)->int {
        const char* v = std::getenv(k);
        if (!v || !*v) return defv;
        try { return std::stoi(std::string(v)); } catch (...) { return defv; }
    };
    const double kMaxDtRatio = std::max(1.5, getenv_double_rt("RT_MAX_DT_RATIO", 2.5));
    // Tracking guard: keep this conservative; large sustained position error can precede unsafe motion.
    const double kMaxQErrInf = std::max(1e-6, getenv_double_rt("RT_MAX_Q_ERR_INF", 0.24));
    const double kMaxQStepInf = std::max(1e-6, getenv_double_rt("RT_MAX_Q_STEP_INF", 0.25));
    const double kMaxQErrInfJog = std::max(kMaxQErrInf, getenv_double_rt("RT_MAX_Q_ERR_INF_JOG", 0.35));
    const double kMaxQStepInfJog = std::max(kMaxQStepInf, getenv_double_rt("RT_MAX_Q_STEP_INF_JOG", 0.30));
    const bool kTrackBlendEnable = (getenv_int_rt("RT_TRACK_BLEND_ENABLE", 0) != 0);
    const double kTrackBlendMin = std::clamp(getenv_double_rt("RT_TRACK_BLEND_MIN", 0.35), 0.05, 1.0);
    const double kTrackBlendDecay = std::clamp(getenv_double_rt("RT_TRACK_BLEND_DECAY", 0.10), 0.0, 1.0);
    const double kTrackBlendRecover = std::clamp(getenv_double_rt("RT_TRACK_BLEND_RECOVER", 0.03), 0.0, 1.0);
    const double kTrackErrSoft = std::max(1e-6, getenv_double_rt("RT_TRACK_ERR_SOFT_RAD", 0.05));
    const double kTrackStepSoft = std::max(1e-6, getenv_double_rt("RT_TRACK_STEP_SOFT_RAD", 0.06));
    const double kOpposeErrTrig = std::max(1e-6, getenv_double_rt("RT_OPPOSE_ERR_TRIG_RAD", 0.03));
    const double kOpposeVelMin = std::max(1e-6, getenv_double_rt("RT_OPPOSE_VEL_MIN_RAD_S", 0.20));
    const double kOpposeVelExcess = std::max(0.0, getenv_double_rt("RT_OPPOSE_VEL_EXCESS_RAD_S", 0.10));
    const double kErrRealignTrig = std::max(1e-6, getenv_double_rt("RT_ERR_REALIGN_TRIG_RAD", 0.28));
    const double kErrRealignStepMax = std::max(1e-6, getenv_double_rt("RT_ERR_REALIGN_STEP_MAX_RAD", 0.03));
    const double kIdleRealignVmaxFloor =
        std::max(0.05, getenv_double_rt("RT_IDLE_REALIGN_VMAX_FLOOR_RAD_S", 0.30));
    const double kIdleRealignStepScale =
        std::clamp(getenv_double_rt("RT_IDLE_REALIGN_STEP_SCALE", 0.35), 0.05, 3.0);
    const int kMaxConsecViol = std::max(1, getenv_int_rt("RT_MAX_VIOL_CONSEC", 3));
    const int kCheckEveryN = std::max(1, getenv_int_rt("RT_SAFETY_CHECK_EVERY_N", 2));
    const int kFaultLatchConsecMotion = std::max(2, getenv_int_rt("RT_FAULT_LATCH_CONSEC_MOTION", 6));
    const uint64_t kJogWatchdogMs = (uint64_t)std::max(400, getenv_int_rt("RT_JOG_WATCHDOG_MS", 2200));
    const double kJogSigmaSoft = std::max(1e-6, getenv_double_rt("RT_JOG_SIGMA_SOFT", 0.12));
    const double kJogSigmaHard = std::max(1e-6, getenv_double_rt("RT_JOG_SIGMA_HARD", 0.04));
    const double kJogErrClamp = std::max(1e-3, getenv_double_rt("RT_JOG_ERR_CLAMP_RAD", 0.015));
    const double kJogErrClampJ1 = std::max(kJogErrClamp, getenv_double_rt("RT_JOG_ERR_CLAMP_J1_RAD", 0.020));
    // J2: keep tighter than other joints, but avoid over-tight clamp that causes stop-pulse chain.
    const double kJogErrClampJ2 = std::clamp(getenv_double_rt("RT_JOG_ERR_CLAMP_J2_RAD", 0.015),
                                             0.002,
                                             0.05);
    const double kJogLeadTime = std::max(0.002, getenv_double_rt("RT_JOG_LEAD_TIME_S", 0.025));
    const double kJogLeadTimeJ2 = std::max(0.002, getenv_double_rt("RT_JOG_LEAD_TIME_J2_S", 0.020));
    // Following-error thresholds for jog protection.
    // Joint jog: prioritize smooth continuous feel; throttle only on larger FE.
    // Cartesian jog: keep earlier FE backoff to protect coupled multi-axis motion.
    const int kJogFeSoftJointCounts = std::max(300, getenv_int_rt("RT_JOG_FE_SOFT_JOINT_COUNTS", 1400));
    const int kJogFeHardJointCounts = std::max(kJogFeSoftJointCounts + 80, getenv_int_rt("RT_JOG_FE_HARD_JOINT_COUNTS", 3000));
    const int kJogFeSoftJointJ2Counts = std::max(200, getenv_int_rt("RT_JOG_FE_SOFT_JOINT_J2_COUNTS", 900));
    const int kJogFeHardJointJ2Counts = std::max(kJogFeSoftJointJ2Counts + 120, getenv_int_rt("RT_JOG_FE_HARD_JOINT_J2_COUNTS", 2000));
    const int kJogFeSoftCartCounts = std::max(100, getenv_int_rt("RT_JOG_FE_SOFT_CART_COUNTS", 220));
    const int kJogFeHardCartCounts = std::max(kJogFeSoftCartCounts + 20, getenv_int_rt("RT_JOG_FE_HARD_CART_COUNTS", 440));
    const int kJogFeSoftCartJ2Counts = std::max(100, getenv_int_rt("RT_JOG_FE_SOFT_CART_J2_COUNTS", 160));
    const int kJogFeHardCartJ2Counts = std::max(kJogFeSoftCartJ2Counts + 40, getenv_int_rt("RT_JOG_FE_HARD_CART_J2_COUNTS", 320));
    const double kJogCartJointVScale = std::clamp(getenv_double_rt("RT_JOG_CART_JOINT_V_SCALE", 0.70), 0.10, 1.00);
    const double kJogCartJointAScale = std::clamp(getenv_double_rt("RT_JOG_CART_JOINT_A_SCALE", 0.60), 0.10, 1.00);
    const double kJogCartJointVScaleJ2 = std::clamp(getenv_double_rt("RT_JOG_CART_JOINT_V_SCALE_J2", 0.65), 0.10, 1.00);
    const double kJogCartJointAScaleJ2 = std::clamp(getenv_double_rt("RT_JOG_CART_JOINT_A_SCALE_J2", 0.60), 0.10, 1.00);
    const double kJogDqDeadband = std::max(1e-6, getenv_double_rt("RT_JOG_DQ_DEADBAND_RAD_S", 1e-4));
    const double kJogDqDeadbandJ2 = std::max(1e-6, getenv_double_rt("RT_JOG_DQ_DEADBAND_J2_RAD_S", 1e-4));
    // For axes not actively commanded in jog, softly re-anchor q_cmd to q_meas to avoid
    // persistent residual torque and vibration (notably in Cartesian jog near redundancy).
    const double kJogPassiveRealignTrig = std::max(1e-4, getenv_double_rt("RT_JOG_PASSIVE_REALIGN_TRIG_RAD", 0.012));
    const double kJogPassiveRealignRate = std::max(1e-3, getenv_double_rt("RT_JOG_PASSIVE_REALIGN_RATE_RAD_S", 0.25));
    const double kJogReleaseAScale = std::clamp(getenv_double_rt("RT_JOG_RELEASE_A_SCALE", 0.25), 0.05, 1.0);
    const double kJogReleaseAScaleJ2 = std::clamp(getenv_double_rt("RT_JOG_RELEASE_A_SCALE_J2", 0.20), 0.05, 1.0);
    const double kJogReleaseAScaleJoint = std::clamp(getenv_double_rt("RT_JOG_RELEASE_A_SCALE_JOINT", 0.25), 0.05, 1.0);
    const double kJogReleaseAScaleJointJ2 = std::clamp(getenv_double_rt("RT_JOG_RELEASE_A_SCALE_JOINT_J2", 0.18), 0.05, 1.0);
    const double kJogOutAccelScaleCart = std::clamp(getenv_double_rt("RT_JOG_OUT_A_SCALE_CART", 0.70), 0.05, 2.0);
    const double kJogOutAccelScaleCartJ2 = std::clamp(getenv_double_rt("RT_JOG_OUT_A_SCALE_CART_J2", 0.55), 0.05, 2.0);
    const double kJogOutAccelScaleJoint = std::clamp(getenv_double_rt("RT_JOG_OUT_A_SCALE_JOINT", 0.85), 0.05, 2.0);
    const double kJogOutAccelScaleJointJ2 = std::clamp(getenv_double_rt("RT_JOG_OUT_A_SCALE_JOINT_J2", 0.70), 0.05, 2.0);
    const double kJogFeAlphaDownRate = std::max(0.5, getenv_double_rt("RT_JOG_FE_ALPHA_DOWN_RATE", 6.0));
    const double kJogFeAlphaUpRate = std::max(0.1, getenv_double_rt("RT_JOG_FE_ALPHA_UP_RATE", 1.8));
    const double kJogIkRefErrSoft = std::max(1e-4, getenv_double_rt("RT_JOG_IK_REF_ERR_SOFT_RAD", 0.010));
    const double kJogIkRefErrHard = std::max(kJogIkRefErrSoft + 1e-4,
                                             getenv_double_rt("RT_JOG_IK_REF_ERR_HARD_RAD", 0.050));
    const double kJogReleaseSnapTol = std::max(2e-4, getenv_double_rt("RT_JOG_RELEASE_SNAP_TOL_RAD", 8e-4));
    // Planner-command guard (non-jog): keep command lead/step bounded against measured feedback
    // to reduce FE bursts and random drive fault-off when trajectory points are locally aggressive.
    const double kPlannerLeadTime = std::max(0.002, getenv_double_rt("RT_PLANNER_LEAD_TIME_S", 0.030));
    const double kPlannerLeadTimeJ2 = std::max(0.002, getenv_double_rt("RT_PLANNER_LEAD_TIME_J2_S", 0.022));
    const double kPlannerStepScale = std::clamp(getenv_double_rt("RT_PLANNER_STEP_SCALE", 1.20), 0.20, 3.00);
    const int kPlannerFeSoftCounts = std::max(100, getenv_int_rt("RT_PLANNER_FE_SOFT_COUNTS", 900));
    const int kPlannerFeHardCounts = std::max(kPlannerFeSoftCounts + 40, getenv_int_rt("RT_PLANNER_FE_HARD_COUNTS", 1800));
    const int kPlannerFeSoftJ2Counts = std::max(100, getenv_int_rt("RT_PLANNER_FE_SOFT_J2_COUNTS", 700));
    const int kPlannerFeHardJ2Counts = std::max(kPlannerFeSoftJ2Counts + 40, getenv_int_rt("RT_PLANNER_FE_HARD_J2_COUNTS", 1400));
    // Non-jog planner guard:
    // default to FE-driven intervention only (avoid distorting preplanned trajectories).
    const bool kPlannerGuardEnable =
        (getenv_int_rt("RT_PLANNER_GUARD_ENABLE", 0) != 0);
    const bool kPlannerGuardStepLeadClamp =
        (getenv_int_rt("RT_PLANNER_GUARD_STEP_LEAD_CLAMP", 0) != 0);
    const bool kPlannerGuardLeadClampOnFe =
        (getenv_int_rt("RT_PLANNER_GUARD_LEAD_CLAMP_ON_FE", 1) != 0);
    // Keep FE guard minimally invasive by default.
    // Uniform whole-vector scaling can inject low-frequency speed modulation
    // on otherwise smooth preplanned trajectories, so keep it opt-in.
    const bool kPlannerGuardUniformScale =
        (getenv_int_rt("RT_PLANNER_GUARD_UNIFORM_SCALE", 0) != 0);
    const double kPlannerGuardVmaxFloor =
        std::max(0.05, getenv_double_rt("RT_PLANNER_GUARD_VMAX_FLOOR_RAD_S", 0.30));
    const double kPlannerGuardLeadClampStepScale =
        std::clamp(getenv_double_rt("RT_PLANNER_GUARD_LEAD_CLAMP_STEP_SCALE", 0.35), 0.05, 3.0);
    const double kPlannerGuardReportEpsRad =
        std::max(1e-8, getenv_double_rt("RT_PLANNER_GUARD_REPORT_EPS_RAD", 2e-4));
    const double kPlannerGuardUniformStepAbsRad =
        std::max(1e-7, getenv_double_rt("RT_PLANNER_GUARD_UNIFORM_STEP_ABS_RAD", 5e-4));
    const double kPlannerGuardUniformStepRel =
        std::clamp(getenv_double_rt("RT_PLANNER_GUARD_UNIFORM_STEP_REL", 0.12), 0.01, 0.90);
    const double kPlannerGuardUniformAlphaMin =
        std::clamp(getenv_double_rt("RT_PLANNER_GUARD_UNIFORM_ALPHA_MIN", 0.15), 0.0, 0.95);
    int planner_guard_clamp_report_count = 0;
    int viol_consec = 0;
    int rt_cycle = 0;
    int rt_realign_count = 0;
    std::array<double, 6> q_cmd_prev_check{};
    std::array<double, 6> q_meas_prev_check{};
    bool q_check_prev_valid = false;
    double q_check_dt_accum = 0.0;
    double track_blend = 1.0;
    const auto period = std::chrono::duration_cast<std::chrono::steady_clock::duration>(
        std::chrono::duration<double>(dt));
    auto next = std::chrono::steady_clock::now();
    auto last_tick = next;

    // ===== 工业化：RT 下发必须“冻结 last_cmd”，严禁用 q_meas 作为 setpoint 源（否则会把编码器抖动写回目标导致振动） =====
    static bool streaming_enabled = false;
    static bool arm_synced = false; // init_complete 之后只做一次同步
    static Eigen::VectorXd q_hold = Eigen::VectorXd::Zero(6);
    static Eigen::VectorXd q_last_sent = Eigen::VectorXd::Zero(6);
    static bool last_sent_valid = false;
    // Split jog velocity state:
    // - jog_dq_req_prev: filtered velocity request after user/safety shaping
    // - jog_dq_out_prev: final RT output velocity actually integrated to q_cmd
    // Keeping them separated avoids sudden pulses when downstream clamps kick in.
    static std::array<double, 6> jog_dq_req_prev{{0.0, 0.0, 0.0, 0.0, 0.0, 0.0}};
    static std::array<double, 6> jog_dq_out_prev{{0.0, 0.0, 0.0, 0.0, 0.0, 0.0}};
    static std::array<double, 6> jog_fe_alpha_prev{{1.0, 1.0, 1.0, 1.0, 1.0, 1.0}};
    static bool jog_dq_prev_valid = false;
    static int jog_last_active_mode = (int)RtJogMode::None;
    // Jog reference command in joint space (hw). Integrated in RT from filtered velocity.
    static std::array<double, 6> jog_qref_state{{0.0, 0.0, 0.0, 0.0, 0.0, 0.0}};
    static bool jog_qref_valid = false;
    static int jog_release_realign_cycles = 0;

    // 初始保持 2s（上电/使能稳定）
    static int hold_cycles_init = -1;
    static int hold_cycles = -1;
    Eigen::VectorXd q_meas(6);
    q_meas.setZero();
    (void)ctx.ec->Get_Joint_Angle_Inplace(q_meas);
    // Axis-specific FE count->rad scale, used by jog lead protection.
    std::array<double, 6> fe_count_to_rad{};
    for (int i = 0; i < 6; ++i)
    {
        const double q0 = ctx.ec->motor[i].Calculate_output_shaft_radian(0);
        const double q1 = ctx.ec->motor[i].Calculate_output_shaft_radian(1);
        double step = std::abs(q1 - q0);
        if (!std::isfinite(step) || step <= 1e-12)
            step = 1e-6;
        fe_count_to_rad[i] = step;
    }
    // ctx.arm->SyncToFeedbackIdle(q_meas, false);

    int feedback_fail_consec = 0;
    int fault_consec_rt = 0;
    bool fault_prev_rt = false;
    int idle_fault_edge_count = 0;
    auto idle_fault_window_t0 = std::chrono::steady_clock::now();
    constexpr int kIdleFaultEdgeLatchCount = 4;
    constexpr auto kIdleFaultEdgeWindow = std::chrono::seconds(5);
    while (!g_stop_requested.load())
    {
        // 0) 测量真实控制周期（秒）
        auto now0 = std::chrono::steady_clock::now();
        double dt_meas = std::chrono::duration<double>(now0 - last_tick).count();
        last_tick = now0;
        if (!(dt_meas > 0.0) || !std::isfinite(dt_meas))
            dt_meas = dt;
        // 1) 故障检测
        if (ctx.ec->Has_Fault())
        {
            // Keep process online. Latch E-STOP immediately only when fault happens during
            // active motion; for idle-state fault, allow DS402 auto-recovery path to run.
            fault_consec_rt = std::min(fault_consec_rt + 1, 1000000);
            const bool fault_rising_edge = !fault_prev_rt;
            fault_prev_rt = true;
            const int jog_mode_before_fault = g_rt_jog_cmd.mode.load(std::memory_order_relaxed);
            const bool motion_active_now = ctx.arm->Is_Motion_Active_Atomic();
            const bool motion_pending_now = ctx.arm->Has_Pending_Motion();
            const bool motion_related_fault =
                motion_active_now ||
                motion_pending_now ||
                (jog_mode_before_fault != (int)RtJogMode::None);
            std::array<EtherCATMaster::AxisDiag, EtherCATMaster::AXES> diag{};
            EtherCATMaster::CommFaultDiagnosis comm_diag{};
            const bool diag_ok = ctx.ec->Get_Axis_Diag(diag);
            const bool comm_diag_ok = ctx.ec->Get_Comm_Fault_Diagnosis(comm_diag);
            const auto comm_cause =
                comm_diag_ok ? comm_diag.cause : EtherCATMaster::CommFaultCause::unknown;
            const char* comm_cause_text = EtherCATMaster::CommFaultCauseToString(comm_cause);
            const int ax = ctx.ec->Last_Fault_Axis();
            const int fe_abs = (diag_ok && ax >= 0 && ax < (int)EtherCATMaster::AXES)
                                   ? std::abs(diag[ax].following_error)
                                   : 0;
            const uint16_t ec_code = (diag_ok && ax >= 0 && ax < (int)EtherCATMaster::AXES)
                                         ? diag[ax].error_code
                                         : 0u;
            const int fe_hard_joint_axis = (ax == 1) ? kJogFeHardJointJ2Counts : kJogFeHardJointCounts;
            const int fe_hard_cart_axis = (ax == 1) ? kJogFeHardCartJ2Counts : kJogFeHardCartCounts;
            const int fe_hard_axis = std::max(fe_hard_joint_axis, fe_hard_cart_axis);
            const bool severe_fe_fault = (fe_abs >= std::max(1, fe_hard_axis));
            // Typical motion/tracking related drive fault codes observed in field logs.
            const bool severe_code_fault =
                (ec_code == 0xff15u) || (ec_code == 0xff22u) ||
                (ec_code == 0xff34u) || (ec_code == 0xff60u);
            const bool severe_motion_fault = severe_fe_fault || severe_code_fault;
            ctx.arm->Request_Stop_RT();
            g_rt_jog_cmd.mode.store((int)RtJogMode::None, std::memory_order_relaxed);
            g_rt_jog_sid_active.store(0, std::memory_order_relaxed);
            for (int i = 0; i < 6; ++i)
            {
                g_rt_jog_cmd.joint_vel_model[i].store(0.0, std::memory_order_relaxed);
                g_rt_jog_cmd.cart_twist_base[i].store(0.0, std::memory_order_relaxed);
                jog_dq_req_prev[i] = 0.0;
                jog_dq_out_prev[i] = 0.0;
                jog_qref_state[i] = 0.0;
            }
            jog_dq_prev_valid = false;
            jog_qref_valid = false;
            jog_last_active_mode = (int)RtJogMode::None;
            jog_release_realign_cycles = 0;
            g_rt_jog_sigma.store(std::numeric_limits<double>::infinity(), std::memory_order_relaxed);
            g_rt_jog_release_active.store(false, std::memory_order_relaxed);
            g_motion_ready.store(false, std::memory_order_relaxed);
            if (motion_related_fault && severe_motion_fault && fault_consec_rt >= kFaultLatchConsecMotion)
            {
                g_e_stop_latched.store(true, std::memory_order_relaxed);
            }
            else if (!motion_related_fault &&
                     fault_rising_edge &&
                     !g_idle_fault_hold.load(std::memory_order_relaxed))
            {
                const auto now_fault = std::chrono::steady_clock::now();
                if (now_fault - idle_fault_window_t0 > kIdleFaultEdgeWindow)
                {
                    idle_fault_window_t0 = now_fault;
                    idle_fault_edge_count = 0;
                }
                idle_fault_edge_count += 1;
                if (idle_fault_edge_count >= kIdleFaultEdgeLatchCount)
                {
                    g_idle_fault_hold.store(true, std::memory_order_relaxed);
                    constexpr uint64_t kIdleFaultHoldCooldownMs = 15000;
                    g_idle_fault_hold_until_ms.store(SteadyNowMs() + kIdleFaultHoldCooldownMs,
                                                     std::memory_order_relaxed);
                    idle_fault_edge_count = 0;
                    idle_fault_window_t0 = now_fault;
                    std::cerr << "[RT fault] idle fault flapping latched -> safety_hold until clear_fault"
                              << " axis=" << ax
                              << " ec=0x" << std::hex << (unsigned)ec_code << std::dec
                              << " cause=" << comm_cause_text
                              << std::endl;
                }
            }
            else if (fault_consec_rt == 1 || (fault_consec_rt % 100) == 0)
            {
                std::cerr << "[RT fault] detected: consec=" << fault_consec_rt
                          << " axis=" << ctx.ec->Last_Fault_Axis()
                          << " motion_active=" << (motion_active_now ? 1 : 0)
                          << " pending=" << (motion_pending_now ? 1 : 0)
                          << " jog_mode=" << jog_mode_before_fault
                          << " cause=" << comm_cause_text
                          << " hw_score=" << (comm_diag_ok ? comm_diag.hw_score : 0u)
                          << " sw_score=" << (comm_diag_ok ? comm_diag.sw_score : 0u)
                          << " flags=0x" << std::hex
                          << (unsigned)(comm_diag_ok ? comm_diag.cause_flags : 0u)
                          << std::dec << std::endl;
                if (diag_ok)
                {
                    if (ax >= 0 && ax < (int)EtherCATMaster::AXES)
                    {
                        std::cerr << "[RT fault] axis_diag axis=" << ax
                                  << " sw=0x" << std::hex << (unsigned)diag[ax].status_word << std::dec
                                  << " mode=" << (int)diag[ax].mode_display
                                  << " ec=0x" << std::hex << (unsigned)diag[ax].error_code << std::dec
                                  << " fe=" << diag[ax].following_error
                                  << " diag_lag_ns=" << (comm_diag_ok ? comm_diag.rt_cycle_lag_ns : 0LL)
                                  << " severe_motion_fault=" << (severe_motion_fault ? 1 : 0)
                                  << std::endl;
                    }
                }
            }
            next += period;
            std::this_thread::sleep_until(next);
            continue;
        }
        fault_consec_rt = 0;
        fault_prev_rt = false;

        // 2) 等待 EtherCAT/驱动初始化完成：未完成时只保持
        if (!ctx.ec->Get_init_complete_flag())
        {
            // init 未完成：持续冻结 last 目标为当前反馈（防止 jump）
            if (!ctx.ec->Get_Joint_Angle_Inplace(q_meas))
            {
                // keep last sent (no jump)
            }
            if (q_meas.size() == 6 && q_meas.allFinite())
            {
                q_last_sent = q_meas;
                last_sent_valid = true;
            }
            arm_synced = false;
            streaming_enabled = false;
            next += period;
            std::this_thread::sleep_until(next);
            continue;
        }

        // 3) 读取反馈
        if (!ctx.ec->Get_Joint_Angle_Inplace(q_meas))
        {
            ctx.arm->Request_Stop_RT();
            const bool pdo_ready = ctx.ec->Is_Process_Data_Ready();
            const bool init_ready = ctx.ec->Get_init_complete_flag();
            // During DS402 transitions, init_complete may temporarily drop; treat as
            // non-fault transient and do not escalate to e-stop.
            if (!pdo_ready || !init_ready)
            {
                feedback_fail_consec = 0;
            }
            else
            {
                feedback_fail_consec = std::min(feedback_fail_consec + 1, 1000000);
                if (feedback_fail_consec == 1 || (feedback_fail_consec % 50) == 0)
                {
                    std::cerr << "[RT feedback] unavailable: consec=" << feedback_fail_consec
                              << " pdo_ready=" << (pdo_ready ? 1 : 0)
                              << " init_ready=" << (init_ready ? 1 : 0) << std::endl;
                }
                if (feedback_fail_consec >= 120)
                    g_e_stop_latched.store(true, std::memory_order_relaxed);
            }
            if (last_sent_valid && q_last_sent.size() == 6 && q_last_sent.allFinite())
            {
                for (int i = 0; i < 6; ++i)
                    q_cmd_prev_check[i] = q_last_sent[i];
            }
            q_check_prev_valid = false;
            hold_cycles = 0;
            track_blend = 1.0;
            next += period;
            std::this_thread::sleep_until(next);
            continue;
        }
        const bool had_feedback_gap = (feedback_fail_consec > 0);
        if (q_meas.size() != 6 || (!q_meas.allFinite()))
        {
            ctx.arm->Request_Stop_RT();
            feedback_fail_consec = std::min(feedback_fail_consec + 1, 1000000);
            if (feedback_fail_consec == 1 || (feedback_fail_consec % 50) == 0)
            {
                std::cerr << "[RT feedback] invalid sample: size=" << q_meas.size()
                          << " consec=" << feedback_fail_consec << std::endl;
            }
            if (feedback_fail_consec >= 120)
                g_e_stop_latched.store(true, std::memory_order_relaxed);
            q_check_prev_valid = false;
            hold_cycles = 0;
            track_blend = 1.0;
            next += period;
            std::this_thread::sleep_until(next);
            continue;
        }
        if (had_feedback_gap)
        {
            // After feedback resumes, realign command baseline to measured pose to avoid
            // one-cycle q_err spikes and false RT safety latches.
            q_last_sent = q_meas;
            last_sent_valid = true;
            q_check_prev_valid = false;
            track_blend = 1.0;
        }
        feedback_fail_consec = 0;

        // 3.1) 规划器反馈更新（保持轻量）
        ctx.arm->Update_Feedback(q_meas, dt);

        // 3.2) init_complete 后只做一次“对齐”：把规划器内部/last_cmd 对齐到当前反馈，避免第一段跳变
        if (!arm_synced)
        {
            // 如果你实现了 SyncToFeedbackIdle，用它；否则 Update_Feedback 的 idle 分支也能完成对齐
            ctx.arm->SyncToFeedbackIdle(q_meas, false);
            q_last_sent = q_meas;
            last_sent_valid = true;

            hold_cycles_init = std::max(1, (int)std::llround(2.0 / dt)); // 约 2s
            hold_cycles = hold_cycles_init;
            q_hold = q_meas;

            arm_synced = true;
        }

        // 4) 生成本周期命令：默认冻结 last_sent（不是 q_meas）
        Eigen::VectorXd q_cmd = last_sent_valid ? q_last_sent : q_meas;
        const Eigen::VectorXd q_prev_sent = q_cmd;
        const bool estop_latched_rt = g_e_stop_latched.load(std::memory_order_relaxed);
        const bool jog_soft_hold_req = (g_rt_jog_soft_hold_req.exchange(0, std::memory_order_relaxed) == 1);
        const bool jog_soft_flush_req = (g_rt_jog_soft_flush_req.exchange(0, std::memory_order_relaxed) == 1);
        const bool jog_hard_stop_req = (g_rt_jog_hard_stop_req.exchange(0, std::memory_order_relaxed) == 1);

        if (jog_soft_flush_req || jog_hard_stop_req)
        {
            // First cycle after jog-mode switch: align RT baseline to current feedback
            // to prevent inheriting stale command lead from previous mode/axis.
            q_cmd = q_meas;
            q_last_sent = q_cmd;
            last_sent_valid = true;
            hold_cycles = 0;
            track_blend = 1.0;
            for (int i = 0; i < 6; ++i)
            {
                jog_dq_req_prev[i] = 0.0;
                jog_dq_out_prev[i] = 0.0;
                jog_qref_state[i] = 0.0;
            }
            jog_dq_prev_valid = false;
            jog_qref_valid = false;
            jog_last_active_mode = (int)RtJogMode::None;
            jog_release_realign_cycles = 0;
            g_rt_jog_sigma.store(std::numeric_limits<double>::infinity(), std::memory_order_relaxed);
        }
        else if (jog_soft_hold_req)
        {
            // Soft stop request on jog release. Keep last command this cycle and let RT
            // decelerate to zero with axis acceleration limits in subsequent cycles.
            q_cmd = q_prev_sent;
            q_last_sent = q_cmd;
            last_sent_valid = true;
            hold_cycles = 0;
            track_blend = 1.0;
            jog_release_realign_cycles = 0;
            g_rt_jog_sigma.store(std::numeric_limits<double>::infinity(), std::memory_order_relaxed);
            if (!jog_dq_prev_valid)
            {
                // Ignore synthetic soft-stop when no jog velocity state exists.
                g_rt_jog_release_active.store(false, std::memory_order_relaxed);
                jog_qref_valid = false;
                jog_last_active_mode = (int)RtJogMode::None;
                for (int i = 0; i < 6; ++i)
                {
                    jog_dq_req_prev[i] = 0.0;
                    jog_dq_out_prev[i] = 0.0;
                    jog_qref_state[i] = 0.0;
                }
            }
        }
        else if (estop_latched_rt)
        {
            ctx.arm->Request_Stop_RT();
            if (!streaming_enabled)
            {
                ctx.ec->Enable_RT_Streaming(true);
                streaming_enabled = true;
            }
            q_cmd = q_meas;
            q_last_sent = q_cmd;
            last_sent_valid = true;
            hold_cycles = 0;
            track_blend = 1.0;
            g_rt_jog_cmd.mode.store((int)RtJogMode::None, std::memory_order_relaxed);
            g_rt_jog_sid_active.store(0, std::memory_order_relaxed);
            for (int i = 0; i < 6; ++i)
            {
                g_rt_jog_cmd.joint_vel_model[i].store(0.0, std::memory_order_relaxed);
                g_rt_jog_cmd.cart_twist_base[i].store(0.0, std::memory_order_relaxed);
                jog_dq_req_prev[i] = 0.0;
                jog_dq_out_prev[i] = 0.0;
                jog_qref_state[i] = 0.0;
            }
            jog_dq_prev_valid = false;
            jog_qref_valid = false;
            jog_last_active_mode = (int)RtJogMode::None;
            jog_release_realign_cycles = 0;
            g_rt_jog_sigma.store(std::numeric_limits<double>::infinity(), std::memory_order_relaxed);
        }
        else if (hold_cycles > 0)
        {
            // 初始保持：冻结到进入保持时的 q_hold
            q_cmd = q_hold;
            q_last_sent = q_cmd;
            last_sent_valid = true;
            hold_cycles--;
        }
        else
        {
            if (!streaming_enabled)
            {
                ctx.ec->Enable_RT_Streaming(true);
                streaming_enabled = true;
            }
            const bool planner_active_rt = ctx.arm->Is_Motion_Active_Atomic();
            const bool planner_pending_rt = ctx.arm->Has_Pending_Motion();
            if (!planner_active_rt && !planner_pending_rt)
            {
                // Idle state: keep last command stable. This avoids snapping back to stale
                // planner internals immediately after RT jog release.
                q_cmd = q_prev_sent;
                q_last_sent = q_cmd;
                last_sent_valid = true;
            }
            else
            {
                // 规划器输出：失败则继续冻结 last_sent（严禁 q_cmd=q_meas）
                Eigen::VectorXd q_out = q_cmd;
                bool ok = ctx.arm->Step_Position_Control(q_out, dt);
                if (ok && q_out.size() == 6 && q_out.allFinite())
                {
                    q_cmd = q_out;
                    q_last_sent = q_cmd;
                    last_sent_valid = true;
                }
                else
                {
                    q_cmd = q_last_sent; // freeze
                }
            }
        }

        // 4.2) Industrial jog overlay (continuous velocity command path).
        //      This bypasses queued point-to-point planning and directly integrates velocity in RT.
        bool jog_applied = false;
        double jog_sigma = std::numeric_limits<double>::infinity();
        const uint64_t now_ms = SteadyNowMs();
        const int jog_mode_raw = g_rt_jog_cmd.mode.load(std::memory_order_relaxed);
        const uint64_t jog_last_ms = g_rt_jog_cmd.last_update_ms.load(std::memory_order_relaxed);
        const uint64_t jog_age_ms = (now_ms >= jog_last_ms) ? (now_ms - jog_last_ms) : 0;
        const bool jog_stale = (jog_last_ms == 0 || jog_age_ms > kJogWatchdogMs);
        const auto src_now = (ControlSource)g_control_source.load(std::memory_order_relaxed);
        const bool hmi_motion_on = g_hmi_motion_enabled.load(std::memory_order_relaxed) && !estop_latched_rt;
        const bool jog_active_for_guard = (jog_mode_raw != (int)RtJogMode::None) &&
                                          !jog_stale &&
                                          src_now == ControlSource::HMI &&
                                          hmi_motion_on;
        if (jog_mode_raw != (int)RtJogMode::None &&
            !jog_stale &&
            src_now == ControlSource::HMI &&
            hmi_motion_on)
        {
            Eigen::VectorXd dq_hw = Eigen::VectorXd::Zero(6);
            bool jog_ok = true;
            const RtJogMode jog_mode = (RtJogMode)jog_mode_raw;
            if (jog_mode == RtJogMode::Joint)
            {
                for (int i = 0; i < 6; ++i)
                    dq_hw[i] = g_rt_jog_cmd.joint_vel_model[i].load(std::memory_order_relaxed);
            }
            else if (jog_mode == RtJogMode::Cartesian)
            {
                Eigen::VectorXd twist_base = Eigen::VectorXd::Zero(6);
                for (int i = 0; i < 6; ++i)
                    twist_base[i] = g_rt_jog_cmd.cart_twist_base[i].load(std::memory_order_relaxed);
                // Use command-side reference for IK to avoid injecting encoder jitter directly
                // into Jacobian inversion; blend back to feedback if command/feedback diverges.
                Eigen::VectorXd q_for_ik = q_meas;
                if (q_prev_sent.size() == 6 && q_prev_sent.allFinite())
                {
                    const double err_inf_ref = (q_prev_sent - q_meas).cwiseAbs().maxCoeff();
                    if (err_inf_ref <= kJogIkRefErrSoft)
                    {
                        q_for_ik = q_prev_sent;
                    }
                    else if (err_inf_ref < kJogIkRefErrHard)
                    {
                        const double w_cmd = std::clamp(
                            (kJogIkRefErrHard - err_inf_ref) /
                                std::max(1e-6, kJogIkRefErrHard - kJogIkRefErrSoft),
                            0.0,
                            1.0);
                        q_for_ik = w_cmd * q_prev_sent + (1.0 - w_cmd) * q_meas;
                    }
                }
                jog_ok = ctx.arm->ComputeJointVelocityFromBaseTwist(q_for_ik,
                                                                    twist_base,
                                                                    &dq_hw,
                                                                    &jog_sigma,
                                                                    nullptr);
                if (jog_ok && std::isfinite(jog_sigma) && jog_sigma < kJogSigmaSoft)
                {
                    const double alpha = std::clamp((jog_sigma - kJogSigmaHard) /
                                                        std::max(1e-6, kJogSigmaSoft - kJogSigmaHard),
                                                    0.0,
                                                    1.0);
                    dq_hw *= alpha;
                }
            }
            else
            {
                jog_ok = false;
            }

            if (jog_ok && dq_hw.size() == 6 && dq_hw.allFinite())
            {
                const double dt_jog = std::max(1e-6, dt_meas);
                std::array<EtherCATMaster::AxisDiag, EtherCATMaster::AXES> jog_axis_diag{};
                const bool jog_diag_ok = ctx.ec->Get_Axis_Diag(jog_axis_diag);
                double cart_fe_alpha = 1.0;
                if (jog_diag_ok && jog_mode == RtJogMode::Cartesian)
                {
                    for (int i = 0; i < 6; ++i)
                    {
                        const int fe_abs = std::abs(jog_axis_diag[i].following_error);
                        const int fe_soft = (i == 1) ? kJogFeSoftCartJ2Counts : kJogFeSoftCartCounts;
                        const int fe_hard = (i == 1) ? kJogFeHardCartJ2Counts : kJogFeHardCartCounts;
                        double alpha = 1.0;
                        if (fe_abs >= fe_hard)
                            alpha = 0.0;
                        else if (fe_abs > fe_soft)
                        {
                            alpha = std::clamp(
                                (double)(fe_hard - fe_abs) / std::max(1.0, (double)(fe_hard - fe_soft)),
                                0.0,
                                1.0);
                        }
                        cart_fe_alpha = std::min(cart_fe_alpha, alpha);
                    }
                }
                std::array<double, 6> lead_clamp_axis{};
                std::array<double, 6> vmax_axis{};
                std::array<double, 6> amax_axis{};
                std::array<double, 6> dq_deadband_axis{};
                std::array<int, 6> fe_hard_axis{};
                for (int i = 0; i < 6; ++i)
                {
                    double lead_clamp_i = kJogErrClamp;
                    if (i == 0)
                        lead_clamp_i = kJogErrClampJ1;
                    else if (i == 1)
                        lead_clamp_i = kJogErrClampJ2;
                    double vmax = std::max(0.01, g_rt_jog_limits.joint_vmax_hw[i].load(std::memory_order_relaxed));
                    double amax = std::max(0.05, g_rt_jog_limits.joint_amax_hw[i].load(std::memory_order_relaxed));
                    if (jog_mode == RtJogMode::Cartesian)
                    {
                        const double v_scale = (i == 1) ? kJogCartJointVScaleJ2 : kJogCartJointVScale;
                        const double a_scale = (i == 1) ? kJogCartJointAScaleJ2 : kJogCartJointAScale;
                        vmax = std::max(0.006, vmax * v_scale);
                        amax = std::max(0.02, amax * a_scale);
                    }
                    vmax_axis[i] = vmax;
                    amax_axis[i] = amax;
                    double dq_des = dq_hw[i];
                    if (jog_mode == RtJogMode::Cartesian)
                        dq_des *= cart_fe_alpha;
                    dq_des = std::clamp(dq_des, -vmax, vmax);
                    const int fe_soft = (jog_mode == RtJogMode::Cartesian)
                                            ? ((i == 1) ? kJogFeSoftCartJ2Counts : kJogFeSoftCartCounts)
                                            : ((i == 1) ? kJogFeSoftJointJ2Counts : kJogFeSoftJointCounts);
                    const int fe_hard = (jog_mode == RtJogMode::Cartesian)
                                            ? ((i == 1) ? kJogFeHardCartJ2Counts : kJogFeHardCartCounts)
                                            : ((i == 1) ? kJogFeHardJointJ2Counts : kJogFeHardJointCounts);
                    fe_hard_axis[i] = fe_hard;
                    if (jog_diag_ok)
                    {
                        const int fe_abs = std::abs(jog_axis_diag[i].following_error);
                        double fe_alpha_target = 1.0;
                        if (fe_abs >= fe_hard)
                        {
                            fe_alpha_target = 0.0;
                        }
                        else if (fe_abs > fe_soft)
                        {
                            fe_alpha_target = std::clamp(
                                (double)(fe_hard - fe_abs) / std::max(1.0, (double)(fe_hard - fe_soft)),
                                0.0,
                                1.0);
                            if (jog_mode == RtJogMode::Joint)
                            {
                                // Keep joint jog authority in soft-FE zone; reserve hard cut for fe_hard.
                                fe_alpha_target = 0.60 + 0.40 * fe_alpha_target;
                            }
                        }
                        const double prev_alpha = std::clamp(jog_fe_alpha_prev[i], 0.0, 1.0);
                        const double alpha_rate = (fe_alpha_target < prev_alpha) ? kJogFeAlphaDownRate : kJogFeAlphaUpRate;
                        const double alpha_step = std::max(1e-6, alpha_rate * dt_jog);
                        double fe_alpha = prev_alpha;
                        if (fe_alpha_target < fe_alpha)
                            fe_alpha = std::max(fe_alpha_target, fe_alpha - alpha_step);
                        else
                            fe_alpha = std::min(fe_alpha_target, fe_alpha + alpha_step);
                        jog_fe_alpha_prev[i] = fe_alpha;
                        dq_des *= fe_alpha;
                        if (fe_abs >= fe_hard)
                        {
                            dq_des = 0.0;
                            jog_dq_req_prev[i] = 0.0;
                            jog_dq_out_prev[i] = 0.0;
                        }
                        else if (fe_abs > fe_soft)
                        {
                            const double alpha = std::clamp(
                                (double)(fe_hard - fe_abs) / std::max(1.0, (double)(fe_hard - fe_soft)),
                                0.0,
                                1.0);
                            dq_des *= alpha;
                            // Soft FE zone: in Cartesian jog keep shrinking lead clamp;
                            // in Joint jog keep lead clamp stable to avoid stop-go oscillation.
                            if (jog_mode == RtJogMode::Cartesian)
                            {
                                const double clamp_floor =
                                    std::max(3.0 * fe_count_to_rad[i], (i == 1) ? 5e-5 : 5e-4);
                                lead_clamp_i = std::max(clamp_floor, lead_clamp_i * alpha);
                            }
                        }
                    }
                    const double dq_deadband = (i == 1) ? kJogDqDeadbandJ2 : kJogDqDeadband;
                    dq_deadband_axis[i] = dq_deadband;
                    if (std::abs(dq_des) < dq_deadband)
                        dq_des = 0.0;
                    if (!jog_dq_prev_valid)
                    {
                        jog_dq_req_prev[i] = 0.0;
                        jog_dq_out_prev[i] = 0.0;
                        jog_fe_alpha_prev[i] = 1.0;
                    }
                    const double max_dq_step = amax * dt_jog;
                    const double dq_step = std::clamp(dq_des - jog_dq_req_prev[i], -max_dq_step, max_dq_step);
                    dq_hw[i] = jog_dq_req_prev[i] + dq_step;
                    if (std::abs(dq_hw[i]) < dq_deadband)
                        dq_hw[i] = 0.0;
                    jog_dq_req_prev[i] = dq_hw[i];
                    const double lead_t = (i == 1) ? kJogLeadTimeJ2 : kJogLeadTime;
                    const double lead_from_vel = std::abs(dq_des) * lead_t;
                    lead_clamp_axis[i] = std::max(1e-6, std::max(lead_clamp_i, lead_from_vel));
                }
                // Industrial jog command synthesis:
                // compute command from previous sent target (not directly from q_meas),
                // then apply lead guard with soft slowdown near the lead limit.
                // This prevents stop-go pulses and q_cmd derivative spikes.
                q_cmd = q_prev_sent;
                if (q_cmd.size() == 6 && q_cmd.allFinite())
                {
                    if (!jog_qref_valid)
                    {
                        for (int i = 0; i < 6; ++i)
                            jog_qref_state[i] = q_prev_sent[i];
                        jog_qref_valid = true;
                    }
                    for (int i = 0; i < 6; ++i)
                    {
                        const double lead_lim = std::max(1e-6, lead_clamp_axis[i]);
                        const double q_prev = q_prev_sent[i];
                        const double lead_prev = q_prev - q_meas[i];
                        double dq_eff = dq_hw[i];
                        const bool pushing_outward =
                            (lead_prev > 0.0 && dq_eff > 0.0) ||
                            (lead_prev < 0.0 && dq_eff < 0.0);
                        const double abs_lead = std::abs(lead_prev);
                        const double soft_zone = std::max(4.0 * fe_count_to_rad[i], 0.60 * lead_lim);
                        if (pushing_outward)
                        {
                            if (abs_lead >= lead_lim)
                            {
                                dq_eff = 0.0;
                            }
                            else if (abs_lead > soft_zone)
                            {
                                const double alpha = std::clamp(
                                    (lead_lim - abs_lead) / std::max(1e-6, lead_lim - soft_zone),
                                    0.0,
                                    1.0);
                                dq_eff *= alpha;
                            }
                        }
                        if (jog_diag_ok && i >= 0 && i < (int)EtherCATMaster::AXES)
                        {
                            const int fe_abs = std::abs(jog_axis_diag[i].following_error);
                            const int fe_hard = fe_hard_axis[i];
                            if (fe_abs >= fe_hard)
                            {
                                // Hard FE region: do not allow extra push in error direction.
                                if (pushing_outward)
                                {
                                    dq_eff = 0.0;
                                }
                            }
                        }
                        const double dq_deadband = dq_deadband_axis[i];
                        if (std::abs(dq_eff) < dq_deadband)
                            dq_eff = 0.0;
                        double q_target = q_prev + dq_eff * dt_jog;
                        const int dir_sign =
                            (dq_eff > dq_deadband) ? 1 :
                            ((dq_eff < -dq_deadband) ? -1 : 0);
                        if (dir_sign > 0)
                        {
                            const double q_hi = q_meas[i] + lead_lim;
                            if (q_target > q_hi)
                                q_target = q_hi;
                            if (q_target < q_prev)
                                q_target = q_prev;
                        }
                        else if (dir_sign < 0)
                        {
                            const double q_lo = q_meas[i] - lead_lim;
                            if (q_target < q_lo)
                                q_target = q_lo;
                            if (q_target > q_prev)
                                q_target = q_prev;
                        }
                        else
                        {
                            q_target = q_prev;
                            if (jog_mode == RtJogMode::Cartesian)
                            {
                                const double err_passive = q_meas[i] - q_prev;
                                if (std::abs(err_passive) > kJogPassiveRealignTrig)
                                {
                                    // Softly follow measured pose on non-commanded axes to prevent
                                    // accumulating a large stale position offset that excites vibration.
                                    const double max_step = std::max(1e-6, kJogPassiveRealignRate * dt_jog);
                                    const double step = std::clamp(err_passive, -max_step, max_step);
                                    q_target = q_prev + step;
                                }
                            }
                        }
                        const double max_step = std::max(1e-6, vmax_axis[i] * dt_jog);
                        double dq_step = std::clamp(q_target - q_prev, -max_step, max_step);
                        if (dir_sign > 0 && dq_step < 0.0)
                            dq_step = 0.0;
                        if (dir_sign < 0 && dq_step > 0.0)
                            dq_step = 0.0;
                        if (jog_mode == RtJogMode::Joint)
                        {
                            const double v_user = g_rt_jog_cmd.joint_vel_model[i].load(std::memory_order_relaxed);
                            if (std::abs(v_user) > dq_deadband && (dq_step * v_user) < 0.0)
                                dq_step = 0.0;
                        }
                        double dq_applied = dq_step / dt_jog;
                        // Final RT output shaping for both Joint and Cartesian jog.
                        // Joint mode uses a lighter scale to preserve responsiveness while
                        // damping FE-induced ripple.
                        const double out_a_scale =
                            (jog_mode == RtJogMode::Cartesian)
                                ? ((i == 1) ? kJogOutAccelScaleCartJ2 : kJogOutAccelScaleCart)
                                : ((i == 1) ? kJogOutAccelScaleJointJ2 : kJogOutAccelScaleJoint);
                        const double amax_out = std::max(0.02, amax_axis[i] * out_a_scale);
                        const double dq_out_step_max = amax_out * dt_jog;
                        dq_applied = jog_dq_out_prev[i] +
                                     std::clamp(dq_applied - jog_dq_out_prev[i],
                                                -dq_out_step_max,
                                                dq_out_step_max);
                        if (dir_sign > 0 && dq_applied < 0.0)
                            dq_applied = 0.0;
                        if (dir_sign < 0 && dq_applied > 0.0)
                            dq_applied = 0.0;
                        double q_next = q_prev + dq_applied * dt_jog;
                        const double toward = q_target - q_prev;
                        if (toward > 0.0 && q_next > q_target)
                            q_next = q_target;
                        else if (toward < 0.0 && q_next < q_target)
                            q_next = q_target;
                        q_cmd[i] = q_next;
                        jog_qref_state[i] = q_cmd[i];
                        dq_applied = (q_cmd[i] - q_prev) / dt_jog;
                        if (std::abs(dq_applied) < dq_deadband)
                            dq_applied = 0.0;
                        jog_dq_out_prev[i] = dq_applied;
                    }
                    q_last_sent = q_cmd;
                    last_sent_valid = true;
                    jog_applied = true;
                    jog_dq_prev_valid = true;
                    jog_last_active_mode = jog_mode_raw;
                    jog_release_realign_cycles = 0;
                }
            }
        }
        bool jog_release_applied = false;
        if (!jog_applied &&
            jog_mode_raw == (int)RtJogMode::None &&
            jog_dq_prev_valid &&
            src_now == ControlSource::HMI &&
            hmi_motion_on &&
            !estop_latched_rt)
        {
            // Smooth deceleration on button release: ramp dq to zero with axis accel limits.
            const double dt_jog = std::max(1e-6, dt_meas);
            q_cmd = q_prev_sent;
            if (q_cmd.size() == 6 && q_cmd.allFinite())
            {
                bool all_zero = true;
                for (int i = 0; i < 6; ++i)
                {
                    const double amax = std::max(0.05, g_rt_jog_limits.joint_amax_hw[i].load(std::memory_order_relaxed));
                    const bool release_from_cart = (jog_last_active_mode == (int)RtJogMode::Cartesian);
                    const double rel_a_scale =
                        release_from_cart
                            ? ((i == 1) ? kJogReleaseAScaleJ2 : kJogReleaseAScale)
                            : ((i == 1) ? kJogReleaseAScaleJointJ2 : kJogReleaseAScaleJoint);
                    const double dq_deadband = (i == 1) ? kJogDqDeadbandJ2 : kJogDqDeadband;
                    const double dq_old = jog_dq_out_prev[i];
                    // Two-stage release: stronger decel at higher speed for shorter coast,
                    // softer near zero to avoid stop impact/rebound.
                    const double speed_norm = std::clamp(std::abs(dq_old) / 0.08, 0.0, 1.0);
                    const double rel_a_scale_eff = rel_a_scale + (1.0 - rel_a_scale) * speed_norm;
                    const double dq_step_max = std::max(1e-6, amax * rel_a_scale_eff * dt_jog);
                    double dq_new = dq_old;
                    if (dq_old > 0.0)
                        dq_new = std::max(0.0, dq_old - dq_step_max);
                    else if (dq_old < 0.0)
                        dq_new = std::min(0.0, dq_old + dq_step_max);
                    if (std::abs(dq_new) < dq_deadband)
                        dq_new = 0.0;

                    const double vmax = std::max(0.01, g_rt_jog_limits.joint_vmax_hw[i].load(std::memory_order_relaxed));
                    const double max_step_q = std::max(1e-6, vmax * dt_jog);
                    const double q_target = q_prev_sent[i] + dq_new * dt_jog;
                    const double dq_step = std::clamp(q_target - q_prev_sent[i], -max_step_q, max_step_q);
                    q_cmd[i] = q_prev_sent[i] + dq_step;
                    jog_dq_req_prev[i] = dq_new;
                    jog_dq_out_prev[i] = dq_new;
                    if (std::abs(dq_new) >= dq_deadband)
                        all_zero = false;
                }
                q_last_sent = q_cmd;
                last_sent_valid = true;
                jog_release_applied = true;
                jog_applied = true;
                if (all_zero)
                {
                    const bool release_from_cart = (jog_last_active_mode == (int)RtJogMode::Cartesian);
                    // End of release: snap tiny residual command-measurement offsets to avoid
                    // visible post-stop rebound while preserving continuity on larger residuals.
                    for (int i = 0; i < 6; ++i)
                    {
                        if (std::abs(q_prev_sent[i] - q_meas[i]) <= kJogReleaseSnapTol)
                            q_cmd[i] = q_meas[i];
                    }
                    q_last_sent = q_cmd;
                    last_sent_valid = true;
                    jog_dq_prev_valid = false;
                    jog_qref_valid = false;
                    jog_last_active_mode = (int)RtJogMode::None;
                    for (int i = 0; i < 6; ++i)
                        jog_qref_state[i] = 0.0;
                    // Joint jog: avoid post-release active realign to prevent visible reverse pulse.
                    // Cartesian jog: keep a short passive realign window for non-commanded axes.
                    jog_release_realign_cycles =
                        release_from_cart ? std::max(1, (int)std::llround(0.12 / dt)) : 0;
                    g_rt_jog_release_active.store(false, std::memory_order_relaxed);
                }
                else
                {
                    g_rt_jog_release_active.store(true, std::memory_order_relaxed);
                }
            }
        }

        if ((jog_mode_raw != (int)RtJogMode::None &&
             (jog_stale || src_now != ControlSource::HMI || !hmi_motion_on)) ||
            (jog_mode_raw == (int)RtJogMode::None && jog_dq_prev_valid && !jog_release_applied))
        {
            g_rt_jog_cmd.mode.store((int)RtJogMode::None, std::memory_order_relaxed);
            g_rt_jog_sid_active.store(0, std::memory_order_relaxed);
            for (int i = 0; i < 6; ++i)
            {
                g_rt_jog_cmd.joint_vel_model[i].store(0.0, std::memory_order_relaxed);
                g_rt_jog_cmd.cart_twist_base[i].store(0.0, std::memory_order_relaxed);
                jog_dq_req_prev[i] = 0.0;
                jog_dq_out_prev[i] = 0.0;
                jog_qref_state[i] = 0.0;
            }
            jog_dq_prev_valid = false;
            jog_qref_valid = false;
            jog_last_active_mode = (int)RtJogMode::None;
            g_rt_jog_sigma.store(std::numeric_limits<double>::infinity(), std::memory_order_relaxed);
            g_rt_jog_release_active.store(false, std::memory_order_relaxed);
        }
        else if (jog_applied && std::isfinite(jog_sigma))
        {
            g_rt_jog_sigma.store(jog_sigma, std::memory_order_relaxed);
        }
        else
        {
            g_rt_jog_sigma.store(std::numeric_limits<double>::infinity(), std::memory_order_relaxed);
            if (jog_mode_raw == (int)RtJogMode::None && !jog_dq_prev_valid)
                g_rt_jog_release_active.store(false, std::memory_order_relaxed);
        }

        // 4.5) 自适应跟踪混合：当实时跟踪误差/步进压力增大时，自动降低每周期指令推进比例，
        //      减少执行层振荡与“自动急停”触发概率。恢复后再逐步回到 1.0。
        if (jog_applied)
        {
            // Jog path already has explicit velocity/acceleration shaping; keep RT blend neutral.
            track_blend = 1.0;
        }
        else if (!kTrackBlendEnable)
        {
            // Keep preplanned trajectory untouched unless explicitly enabling adaptive blend.
            track_blend = 1.0;
        }
        else if (q_prev_sent.size() == 6 && q_prev_sent.allFinite())
        {
            const double err_inf_pre = (q_cmd - q_meas).cwiseAbs().maxCoeff();
            const double step_inf_pre = (q_cmd - q_prev_sent).cwiseAbs().maxCoeff();
            const double stress_err = err_inf_pre / std::max(1e-6, kTrackErrSoft);
            const double stress_step = step_inf_pre / std::max(1e-6, kTrackStepSoft);
            const double stress = std::max(stress_err, stress_step);
            if (stress > 1.0) {
                const double decay = kTrackBlendDecay * std::min(2.0, stress - 1.0);
                track_blend = std::max(kTrackBlendMin, track_blend - decay);
            } else {
                track_blend = std::min(1.0, track_blend + kTrackBlendRecover);
            }
            const double blend = std::clamp(track_blend, kTrackBlendMin, 1.0);
            q_cmd = q_prev_sent + blend * (q_cmd - q_prev_sent);
        }
        else
        {
            track_blend = 1.0;
        }
        q_last_sent = q_cmd;
        last_sent_valid = true;
        const bool planner_idle_guard = !ctx.arm->Is_Motion_Active_Atomic() &&
                                        !ctx.arm->Has_Pending_Motion() &&
                                        !jog_active_for_guard;
        if (planner_idle_guard && jog_release_realign_cycles > 0 &&
            q_prev_sent.size() == 6 && q_prev_sent.allFinite())
        {
            const double max_step = std::max(1e-5, 0.30 * dt); // <=0.30rad/s release realign rate
            bool aligned = true;
            for (int i = 0; i < 6; ++i)
            {
                const double diff = q_meas[i] - q_prev_sent[i];
                const double step = std::clamp(diff, -max_step, max_step);
                q_cmd[i] = q_prev_sent[i] + step;
                if (std::abs(diff) > 3e-4)
                    aligned = false;
            }
            q_last_sent = q_cmd;
            last_sent_valid = true;
            if (aligned)
                jog_release_realign_cycles = 0;
            else
                --jog_release_realign_cycles;
        }
        if (planner_idle_guard)
        {
            const double idle_err_inf = (q_cmd - q_meas).cwiseAbs().maxCoeff();
            if (!std::isfinite(idle_err_inf) || idle_err_inf > 0.08)
            {
                // Runtime returned to idle while command/feedback diverged (common after
                // jog release or transient). Re-align instead of escalating to e-stop.
                // Use a bounded per-cycle correction to avoid one-shot command jumps.
                const double dt_realign = std::max(1e-6, dt_meas);
                for (int i = 0; i < 6; ++i)
                {
                    const double vmax_i = std::max(
                        kIdleRealignVmaxFloor,
                        g_rt_jog_limits.joint_vmax_hw[i].load(std::memory_order_relaxed));
                    const double step_limit =
                        std::max(1e-6, vmax_i * dt_realign * kIdleRealignStepScale);
                    const double diff = q_meas[i] - q_prev_sent[i];
                    q_cmd[i] = q_prev_sent[i] + std::clamp(diff, -step_limit, step_limit);
                }
                q_last_sent = q_cmd;
                last_sent_valid = true;
                q_check_prev_valid = false;
                viol_consec = 0;
                track_blend = 1.0;
                jog_release_realign_cycles = 0;
            }
        }
        // Planner command guard (non-jog): clamp lead/step and FE-driven outward push.
        // This reduces random drive trip caused by transient aggressive setpoint jumps.
        if (kPlannerGuardEnable &&
            !planner_idle_guard &&
            !jog_applied &&
            !estop_latched_rt &&
            q_prev_sent.size() == 6 &&
            q_prev_sent.allFinite() &&
            q_cmd.size() == 6 &&
            q_cmd.allFinite())
        {
            std::array<EtherCATMaster::AxisDiag, EtherCATMaster::AXES> planner_axis_diag{};
            const bool planner_diag_ok = ctx.ec->Get_Axis_Diag(planner_axis_diag);
            const Eigen::VectorXd q_cmd_raw = q_cmd;
            int clamp_axes = 0;
            int clamp_axes_report = 0;
            double worst_lead = 0.0;
            double uniform_guard_alpha = 1.0;
            bool uniform_guard_active = false;
            bool hard_fe_clamp_hit = false;
            double max_abs_raw_step = 0.0;
            for (int i = 0; i < 6; ++i)
            {
                max_abs_raw_step = std::max(max_abs_raw_step, std::abs(q_cmd_raw[i] - q_prev_sent[i]));
            }
            const double dt_guard = std::max(1e-6, dt_meas);
            for (int i = 0; i < 6; ++i)
            {
                const double vmax_i = std::max(
                    kPlannerGuardVmaxFloor,
                    g_rt_jog_limits.joint_vmax_hw[i].load(std::memory_order_relaxed));
                const double lead_time_i = (i == 1) ? kPlannerLeadTimeJ2 : kPlannerLeadTime;
                const double lead_limit = std::max(1e-4, vmax_i * lead_time_i);
                const double step_limit = std::max(1e-5, vmax_i * dt_guard * kPlannerStepScale);
                const double q_prev_i = q_prev_sent[i];
                const double q_meas_i = q_meas[i];
                const double q_cmd_i = q_cmd[i];
                double q_guard_i = q_cmd_i;
                int fe_abs = 0;
                int fe_soft = (i == 1) ? kPlannerFeSoftJ2Counts : kPlannerFeSoftCounts;
                int fe_hard = (i == 1) ? kPlannerFeHardJ2Counts : kPlannerFeHardCounts;
                bool axis_fe_stressed = false;

                // Optional per-cycle step clamp (disabled by default for preplanned motion).
                if (kPlannerGuardStepLeadClamp)
                {
                    q_guard_i = q_prev_i + std::clamp(q_guard_i - q_prev_i, -step_limit, step_limit);
                }

                if (planner_diag_ok && i >= 0 && i < (int)EtherCATMaster::AXES)
                {
                    fe_abs = std::abs(planner_axis_diag[i].following_error);
                    axis_fe_stressed = (fe_abs >= fe_soft);
                    const double cmd_step = q_guard_i - q_prev_i;
                    const double err_i = q_guard_i - q_meas_i;
                    const bool pushing_outward =
                        ((cmd_step > 0.0 && err_i > 0.0) || (cmd_step < 0.0 && err_i < 0.0));
                    if (pushing_outward && fe_abs >= fe_hard)
                    {
                        q_guard_i = q_prev_i;
                        hard_fe_clamp_hit = true;
                    }
                    else if (pushing_outward && fe_abs >= fe_soft)
                    {
                        const double alpha = std::clamp(
                            (double)(fe_hard - fe_abs) / std::max(1.0, (double)(fe_hard - fe_soft)),
                            0.0,
                            1.0);
                        q_guard_i = q_prev_i + alpha * cmd_step;
                    }
                }

                // Lead clamp:
                // - when step/lead clamp mode enabled -> always enforce
                // - otherwise only enforce under FE stress
                bool apply_lead_clamp = kPlannerGuardStepLeadClamp;
                if (kPlannerGuardLeadClampOnFe)
                {
                    apply_lead_clamp = axis_fe_stressed;
                }
                if (apply_lead_clamp)
                {
                    const double q_clamped =
                        std::clamp(q_guard_i, q_meas_i - lead_limit, q_meas_i + lead_limit);
                    if (kPlannerGuardStepLeadClamp)
                    {
                        q_guard_i = q_clamped;
                    }
                    else
                    {
                        // FE-only mode: avoid one-shot snapping to feedback corridor.
                        // Pull back with a bounded correction step to preserve trajectory continuity.
                        const double correction_limit =
                            std::max(1e-6, step_limit * kPlannerGuardLeadClampStepScale);
                        q_guard_i = q_guard_i +
                                    std::clamp(q_clamped - q_guard_i,
                                               -correction_limit,
                                               correction_limit);
                    }
                }

                if (kPlannerGuardUniformScale && !kPlannerGuardStepLeadClamp)
                {
                    const double delta_raw = q_cmd_i - q_prev_i;
                    const double significant_step =
                        std::max(kPlannerGuardUniformStepAbsRad,
                                 max_abs_raw_step * kPlannerGuardUniformStepRel);
                    if (std::abs(delta_raw) > significant_step)
                    {
                        const double alpha_i = (q_guard_i - q_prev_i) / delta_raw;
                        if (std::isfinite(alpha_i))
                        {
                            const double alpha_clamped = std::clamp(alpha_i, 0.0, 1.0);
                            if (alpha_clamped < 1.0 - 1e-9)
                            {
                                uniform_guard_alpha = std::min(uniform_guard_alpha, alpha_clamped);
                                uniform_guard_active = true;
                            }
                        }
                    }
                }

                const bool changed = (std::abs(q_guard_i - q_cmd_i) > kPlannerGuardReportEpsRad);
                if (changed)
                {
                    ++clamp_axes;
                    if (axis_fe_stressed)
                    {
                        ++clamp_axes_report;
                    }
                }
                q_cmd[i] = q_guard_i;
                worst_lead = std::max(worst_lead, std::abs(q_cmd[i] - q_meas_i));
            }
            if (kPlannerGuardUniformScale && !kPlannerGuardStepLeadClamp &&
                uniform_guard_active &&
                !hard_fe_clamp_hit &&
                uniform_guard_alpha >= kPlannerGuardUniformAlphaMin &&
                uniform_guard_alpha < 1.0 - 1e-9)
            {
                clamp_axes = 0;
                clamp_axes_report = 0;
                worst_lead = 0.0;
                for (int i = 0; i < 6; ++i)
                {
                    const double q_prev_i = q_prev_sent[i];
                    const double q_cmd_i = q_cmd_raw[i];
                    const double q_uniform =
                        q_prev_i + uniform_guard_alpha * (q_cmd_i - q_prev_i);
                    const bool changed =
                        (std::abs(q_uniform - q_cmd_i) > kPlannerGuardReportEpsRad);
                    if (changed)
                    {
                        ++clamp_axes;
                        if (planner_diag_ok && i >= 0 && i < (int)EtherCATMaster::AXES)
                        {
                            const int fe_abs =
                                std::abs(planner_axis_diag[i].following_error);
                            const int fe_soft = (i == 1) ? kPlannerFeSoftJ2Counts
                                                         : kPlannerFeSoftCounts;
                            if (fe_abs >= fe_soft)
                            {
                                ++clamp_axes_report;
                            }
                        }
                    }
                    q_cmd[i] = q_uniform;
                    worst_lead = std::max(worst_lead, std::abs(q_cmd[i] - q_meas[i]));
                }
            }
            if (clamp_axes > 0)
            {
                q_last_sent = q_cmd;
                last_sent_valid = true;
                // Feed planner-side stress adaptation only with FE-stressed clamps.
                if (clamp_axes_report > 0)
                {
                    ctx.arm->Report_Runtime_Planner_Guard_Clamp(clamp_axes_report, worst_lead);
                }
                ++planner_guard_clamp_report_count;
                if (planner_guard_clamp_report_count == 1 || (planner_guard_clamp_report_count % 200) == 0)
                {
                    std::cerr << "[RT planner_guard] clamped axes=" << clamp_axes
                              << " stressed_axes=" << clamp_axes_report
                              << " worst_lead=" << worst_lead
                              << " uniform_alpha="
                              << ((kPlannerGuardUniformScale && uniform_guard_active)
                                      ? uniform_guard_alpha
                                      : 1.0)
                              << " dt=" << dt_guard << std::endl;
                }
            }
        }
        // ===== RT safety checks =====
        q_check_dt_accum += dt_meas;
        if ((rt_cycle++ % kCheckEveryN) == 0)
        {
            const double dt_ratio = dt_meas / dt;
            const double q_err_inf = (q_cmd - q_meas).cwiseAbs().maxCoeff();
            double q_step_inf = 0.0;
            if (q_check_prev_valid) {
                for (int i = 0; i < 6; ++i) q_step_inf = std::max(q_step_inf, std::abs(q_cmd[i] - q_cmd_prev_check[i]));
            }
            const double dt_span = std::max(1e-6, q_check_dt_accum);
            q_check_dt_accum = 0.0;
            bool oppose_bad = false;
            int oppose_joint = -1;
            double oppose_err = 0.0;
            double oppose_dq_meas = 0.0;
            double oppose_dq_cmd = 0.0;
            if (q_check_prev_valid)
            {
                for (int i = 0; i < 6; ++i)
                {
                    const double dq_cmd_i = (q_cmd[i] - q_cmd_prev_check[i]) / dt_span;
                    const double dq_meas_i = (q_meas[i] - q_meas_prev_check[i]) / dt_span;
                    const double err_i = q_cmd[i] - q_meas[i];
                    const bool oppose_dir = (dq_cmd_i * dq_meas_i) < -1e-6;
                    if (std::abs(err_i) > kOpposeErrTrig &&
                        oppose_dir &&
                        std::abs(dq_meas_i) > kOpposeVelMin &&
                        std::abs(dq_meas_i) > (std::abs(dq_cmd_i) + kOpposeVelExcess))
                    {
                        oppose_bad = true;
                        oppose_joint = i;
                        oppose_err = err_i;
                        oppose_dq_meas = dq_meas_i;
                        oppose_dq_cmd = dq_cmd_i;
                        break;
                    }
                }
            }
            for (int i = 0; i < 6; ++i)
            {
                q_cmd_prev_check[i] = q_cmd[i];
                q_meas_prev_check[i] = q_meas[i];
            }
            q_check_prev_valid = true;

            bool bad = false;
            const bool planner_active_guard = ctx.arm->Is_Motion_Active_Atomic() || ctx.arm->Has_Pending_Motion();
            const bool tracking_guard_enabled = ctx.arm->Is_Motion_Active_Atomic() || jog_active_for_guard;
            const double q_err_limit = jog_active_for_guard ? kMaxQErrInfJog : kMaxQErrInf;
            const double q_step_limit = jog_active_for_guard ? kMaxQStepInfJog : kMaxQStepInf;
            const bool recover_by_realign =
                (!planner_active_guard) &&
                (!jog_active_for_guard) &&
                (!oppose_bad) &&
                std::isfinite(q_err_inf) &&
                std::isfinite(q_step_inf) &&
                (q_err_inf > std::max(q_err_limit, kErrRealignTrig)) &&
                (q_step_inf <= kErrRealignStepMax);
            if (recover_by_realign)
            {
                // Instead of latching E-STOP on a mostly-static large offset (typical after
                // transient planner/jog handover), re-align command baseline to measured pose.
                // Use a bounded per-cycle correction to avoid one-shot command jumps.
                const double dt_realign = std::max(1e-6, dt_meas);
                for (int i = 0; i < 6; ++i)
                {
                    const double vmax_i = std::max(
                        kIdleRealignVmaxFloor,
                        g_rt_jog_limits.joint_vmax_hw[i].load(std::memory_order_relaxed));
                    const double step_limit =
                        std::max(1e-6, vmax_i * dt_realign * kIdleRealignStepScale);
                    const double diff = q_meas[i] - q_prev_sent[i];
                    q_cmd[i] = q_prev_sent[i] + std::clamp(diff, -step_limit, step_limit);
                }
                q_last_sent = q_cmd;
                last_sent_valid = true;
                for (int i = 0; i < 6; ++i)
                {
                    q_cmd_prev_check[i] = q_cmd[i];
                    q_meas_prev_check[i] = q_meas[i];
                }
                q_check_prev_valid = true;
                q_check_dt_accum = 0.0;
                viol_consec = 0;
                track_blend = 1.0;
                ++rt_realign_count;
                if (rt_realign_count == 1 || (rt_realign_count % 100) == 0)
                {
                    std::cerr << "[RT safety] realign: q_err_inf=" << q_err_inf
                              << " q_step_inf=" << q_step_inf
                              << " active=" << (ctx.arm->Is_Motion_Active_Atomic() ? 1 : 0)
                              << " jog=" << (jog_active_for_guard ? 1 : 0) << std::endl;
                }
            }
            const bool dt_bad = (!std::isfinite(dt_ratio) || dt_ratio > kMaxDtRatio);
            if (dt_bad)
            {
                // Avoid false e-stop on isolated scheduler hiccups while idle.
                // During motion, or with very large jitter, keep strict latch behavior.
                if (tracking_guard_enabled || (!std::isfinite(dt_ratio)))
                {
                    bad = true;
                }
                else if (dt_ratio > (kMaxDtRatio * 2.0))
                {
                    const bool idle_near_static =
                        std::isfinite(q_err_inf) &&
                        std::isfinite(q_step_inf) &&
                        q_err_inf <= 5e-3 &&
                        q_step_inf <= 5e-4;
                    if (!idle_near_static)
                    {
                        bad = true;
                    }
                    else
                    {
                        static int idle_dt_spike_count = 0;
                        ++idle_dt_spike_count;
                        if (idle_dt_spike_count == 1 || (idle_dt_spike_count % 50) == 0)
                        {
                            std::cerr << "[RT safety] idle_dt_spike ignored: dt_ratio=" << dt_ratio
                                      << " q_err_inf=" << q_err_inf
                                      << " q_step_inf=" << q_step_inf << std::endl;
                        }
                    }
                }
            }
            if (tracking_guard_enabled && !recover_by_realign)
            {
                if (!std::isfinite(q_err_inf) || q_err_inf > q_err_limit) bad = true;
                if (!std::isfinite(q_step_inf) || q_step_inf > q_step_limit) bad = true;
                if (oppose_bad && !jog_active_for_guard) bad = true;
            }

            if (bad)
                viol_consec++;
            else
                viol_consec = std::max(0, viol_consec - 1);

            if (viol_consec >= kMaxConsecViol)
            {                // RT-safe stop and latch e-stop without killing the process.
                // do NOT take locks here.
                std::cerr << "[RT safety] stop: dt_ratio=" << dt_ratio
                          << " q_err_inf=" << q_err_inf
                          << " q_step_inf=" << q_step_inf;
                if (oppose_bad)
                {
                    std::cerr << " oppose_joint=J" << (oppose_joint + 1)
                              << " err=" << oppose_err
                              << " dq_meas=" << oppose_dq_meas
                              << " dq_cmd=" << oppose_dq_cmd;
                }
                std::cerr << std::endl;
                ctx.arm->Request_Stop_RT();
                g_e_stop_latched.store(true, std::memory_order_relaxed);
                g_rt_jog_cmd.mode.store((int)RtJogMode::None, std::memory_order_relaxed);
                g_rt_jog_sid_active.store(0, std::memory_order_relaxed);
                for (int i = 0; i < 6; ++i)
                {
                    g_rt_jog_cmd.joint_vel_model[i].store(0.0, std::memory_order_relaxed);
                    g_rt_jog_cmd.cart_twist_base[i].store(0.0, std::memory_order_relaxed);
                    jog_dq_req_prev[i] = 0.0;
                    jog_dq_out_prev[i] = 0.0;
                    jog_qref_state[i] = 0.0;
                }
                jog_dq_prev_valid = false;
                jog_qref_valid = false;
                jog_last_active_mode = (int)RtJogMode::None;
                jog_release_realign_cycles = 0;
                g_rt_jog_sigma.store(std::numeric_limits<double>::infinity(), std::memory_order_relaxed);
                q_cmd = q_meas;
                q_last_sent = q_meas;
                last_sent_valid = true;
                q_check_prev_valid = false;
                viol_consec = 0;
                track_blend = 1.0;
            }
        }

        static int div = 0;
        if ((div++ % 50) == 0)
        {
            // RT debug: don't look only at q_cmd0; for Cartesian moves, joint0 may barely change.
            static Eigen::VectorXd q_cmd_prev = q_cmd;
            const double q_err_inf = (q_cmd - q_meas).cwiseAbs().maxCoeff();
            const double q_step_inf = (q_cmd - q_cmd_prev).cwiseAbs().maxCoeff();
            q_cmd_prev = q_cmd;

            /*std::cout << "[RT] active=" << (ctx.arm->Is_Motion_Active_Atomic()? 1 : 0)
                 << " q_err_inf=" << q_err_inf
                 << " q_step_inf=" << q_step_inf
                 << " dt_meas=" << dt_meas
                 << " q_cmd0=" << q_cmd[0] << " q_cmd2=" << q_cmd[2] << " q_cmd3=" << q_cmd[3]
                 << std::endl;*/
        }
        // 4.9) RT 记录（保持你原来的逻辑，不改）
        static bool dbg_init = false;
        static Eigen::VectorXd q_meas_prev, q_cmd_prev;
        static Eigen::VectorXd dq_meas_f, dq_cmd_f;
        static double t_rt = 0.0;

        if (!dbg_init)
        {
            q_meas_prev = q_meas;
            q_cmd_prev = q_cmd;
            dq_meas_f = Eigen::VectorXd::Zero(6);
            dq_cmd_f = Eigen::VectorXd::Zero(6);
            dbg_init = true;
            t_rt = 0.0;
        }

        const double dtv = dt_meas;
        if (dtv > 1e-6 && std::isfinite(dtv))
        {
            Eigen::VectorXd dq_m = (q_meas - q_meas_prev) / dtv;
            Eigen::VectorXd dq_c = (q_cmd - q_cmd_prev) / dtv;
            const double alpha = 0.2;
            dq_meas_f = (1.0 - alpha) * dq_meas_f + alpha * dq_m;
            dq_cmd_f = (1.0 - alpha) * dq_cmd_f + alpha * dq_c;
        }
        q_meas_prev = q_meas;
        q_cmd_prev = q_cmd;

        t_rt += dt_meas;

        if (g_rtlog_enable.load(std::memory_order_relaxed))
        {
            size_t wi = g_rtlog_n.fetch_add(1, std::memory_order_relaxed);
            if (wi < kRtLogCap)
            {
                RtCsvSample s;
                s.t = t_rt;
                s.dt = dt_meas;
                s.err_inf = (q_cmd - q_meas).cwiseAbs().maxCoeff();
                for (int i = 0; i < 6; ++i)
                {
                    s.q_meas[i] = q_meas[i];
                    s.q_cmd[i] = q_cmd[i];
                    s.err[i] = q_cmd[i] - q_meas[i];
                    s.dq_meas[i] = dq_meas_f[i];
                    s.dq_cmd[i] = dq_cmd_f[i];
                }

                // extended diagnostics (RT-safe atomics)
                s.motion_active = (ctx.arm->Is_Motion_Active_Atomic() || jog_applied) ? 1 : 0;
                s.fb_pending_us = static_cast<double>(ctx.arm->Consume_Feedback_Pending_Us());
                s.lock_wait_us = static_cast<double>(ctx.arm->Consume_Last_Lock_Wait_Us());
                s.track_blend = track_blend;

                if (jog_applied)
                {
                    // RT jog bypasses planner queue; expose actual RT-stream command in q_plan/q_send/dq_out.
                    for (int i = 0; i < 6; ++i)
                    {
                        s.q_plan[i] = q_cmd[i];
                        s.q_send[i] = q_cmd[i];
                        s.dq_out[i] = dq_cmd_f[i];
                    }
                }
                else
                {
                    Eigen::VectorXd q_plan_hw, q_send_hw, dq_out_hw;
                    if (ctx.arm->TryGet_Last_Planned_Hw(q_plan_hw) && q_plan_hw.size() == 6)
                        for (int i = 0; i < 6; ++i)
                            s.q_plan[i] = q_plan_hw[i];
                    else
                        for (int i = 0; i < 6; ++i)
                            s.q_plan[i] = std::numeric_limits<double>::quiet_NaN();

                    if (ctx.arm->TryGet_Last_Send_Hw(q_send_hw) && q_send_hw.size() == 6)
                        for (int i = 0; i < 6; ++i)
                            s.q_send[i] = q_send_hw[i];
                    else
                        for (int i = 0; i < 6; ++i)
                            s.q_send[i] = std::numeric_limits<double>::quiet_NaN();

                    if (ctx.arm->TryGet_Last_Dq_Out_Hw(dq_out_hw) && dq_out_hw.size() == 6)
                        for (int i = 0; i < 6; ++i)
                            s.dq_out[i] = dq_out_hw[i];
                    else
                        for (int i = 0; i < 6; ++i)
                            s.dq_out[i] = std::numeric_limits<double>::quiet_NaN();
                }

                g_rtlog_buf[wi] = s;
            }
        }

        // 5) 下发到 EtherCAT
        ctx.ec->Set_Target_Joint_Position(q_cmd);

        // std::cout<<"cmd sending."<<q_cmd.transpose()<<"\n.";
        //  6) 周期睡眠
        next += period;
        auto now_sleep = std::chrono::steady_clock::now();
        if (now_sleep > next + 2 * period)
        {
            next = now_sleep;
        }
        std::this_thread::sleep_until(next);
    }
}

int main(int argc, char** argv)
{
    install_signal_handlers();
    if (argc > 0 && argv != nullptr && argv[0] != nullptr)
    {
        std::cout << "[main] binary_path=" << argv[0] << "\n";
    }
    // 0.通用参数设置
    auto deg2rad = [](double deg)
    { return deg * 3.14159265358979323846 / 180.0; };
    const double dt = 0.008;
    const double ec_cycle_s = static_cast<double>(CYCLE_TIME) * 1e-9;
    if (std::abs(ec_cycle_s - dt) > 1e-9)
    {
        std::cerr << "[main][warn] control dt mismatch: main_dt_s=" << dt
                  << " ethercat_cycle_s=" << ec_cycle_s << "\n";
    }
    else
    {
        std::cout << "[main] control cycle aligned: " << dt * 1000.0 << " ms\n";
    }
    Eigen::VectorXd qmax(6), qmin(6);
    qmax << deg2rad(175), deg2rad(180), deg2rad(180), deg2rad(360), deg2rad(180), deg2rad(360);
    qmin << -deg2rad(175), -deg2rad(180), -deg2rad(180), -deg2rad(360), -deg2rad(180), -deg2rad(360);
    const char* env_urdf_main = std::getenv("ROBOT_URDF");
    const std::string urdf_path = robot::DefaultProjectUrdfPath();
    if (env_urdf_main && *env_urdf_main)
    {
        std::cout << "[main] ROBOT_URDF ignored: URDF is fixed to project include/robot.\n";
    }
    if (!std::filesystem::exists(urdf_path))
    {
        std::cerr << "[main] URDF not found at project path: " << urdf_path << "\n";
        return -1;
    }
    Eigen::VectorXd offset = Eigen::VectorXd::Zero(6); // 关节偏置
    Eigen::VectorXd joint_sign = Eigen::VectorXd::Ones(6); // 关节方向（HW->Model），元素应为±1
    Eigen::VectorXd vmax = Eigen::VectorXd::Zero(6);   // 关节速度限制
    Eigen::VectorXd amax = Eigen::VectorXd::Zero(6);   // 关节加速度限制
    Eigen::VectorXd jmax = Eigen::VectorXd::Zero(6);   // 关节Jerk限制
         // 固定使用标定偏置：禁止外部输入覆盖（例如环境变量），避免运行时偏置漂移。
    //offset << 0.041289345, -0.591442628, -0.031933062, 0.034033398, 0.005741836, 3.021913259;
    offset << -0.041136400, 0.979458327, -0.031991300, -0.034044000, -0.005735440, -3.021910000;
      // offset << 0.041289345, 0.979353698, -0.031933062, 0.034033398, -0.005741836, -3.021913259;
   // offset << 0.041289345, -0.979353698, -0.031933062, 0.034033398, -0.005741836, -3.021913259;
    // offset << 0, 0.591442628, 0, 0, 0, 0;
    //offset<<0,0,0,0,0,0;-0.97935369878978000000000000 

    vmax << 1.75, 1.64, 2.09, 3.576, 3.837, 4.535;
    amax << 5, 5, 5, 20, 20, 20;
    jmax << 40, 40, 40, 80, 80, 80;
    std::string joint_sign_source = "builtin_default(+1)";
    {
        Eigen::VectorXd env_sign(6);
        if (ParseEnvVector6("ROBOT_JOINT_SIGN", env_sign))
        {
            bool ok = true;
            for (int i = 0; i < 6; ++i)
            {
                if (!std::isfinite(env_sign[i]) || std::abs(env_sign[i]) < 0.5)
                {
                    ok = false;
                    break;
                }
                joint_sign[i] = (env_sign[i] >= 0.0) ? 1.0 : -1.0;
            }
            if (!ok)
            {
                std::cerr << "[main] ROBOT_JOINT_SIGN invalid, fallback to all +1\n";
                joint_sign = Eigen::VectorXd::Ones(6);
                joint_sign_source = "env_invalid_fallback(+1)";
            }
            else
            {
                joint_sign_source = "env:ROBOT_JOINT_SIGN";
            }
        }
        else
        {
            const char* auto_sign_env = std::getenv("ROBOT_JOINT_SIGN_AUTO_FROM_URDF");
            bool auto_sign = false;
            if (auto_sign_env && *auto_sign_env)
            {
                auto_sign = (!std::strcmp(auto_sign_env, "1") ||
                             !std::strcmp(auto_sign_env, "true") ||
                             !std::strcmp(auto_sign_env, "TRUE") ||
                             !std::strcmp(auto_sign_env, "yes") ||
                             !std::strcmp(auto_sign_env, "YES"));
            }
            if (auto_sign)
            {
                Eigen::VectorXd inferred_sign(6);
                std::string infer_error;
                if (InferJointSignFromUrdfAxis(urdf_path, inferred_sign, &infer_error))
                {
                    joint_sign = inferred_sign;
                    joint_sign_source = "urdf_axis:auto";
                }
                else
                {
                    std::cerr << "[main] ROBOT_JOINT_SIGN auto-infer failed: " << infer_error
                              << ", fallback to all +1\n";
                    joint_sign = Eigen::VectorXd::Ones(6);
                    joint_sign_source = "urdf_axis_infer_failed(+1)";
                }
            }
            else
            {
                joint_sign_source = "builtin_default(+1)_auto_infer_disabled";
            }
        }
    }
    std::cout << "[main] JOINT_OFFSET source=fixed_builtin\n";
        std::cout << "[main] q_offset(hw->model)=" << offset.transpose() << "\n";
    std::cout << "[main] q_sign(hw->model)=" << joint_sign.transpose() << "\n";
    std::cout << "[main] q_sign source=" << joint_sign_source << "\n";
    std::cout << "[main] urdf_path=" << urdf_path << "\n";
    std::cout << "[main] urdf_policy=project_include_robot_only\n";
    std::cout << "[main] output_dir=" << RuntimeOutputDir().string() << "\n";
    const Eigen::VectorXd vmax_cmd = vmax * 0.5;
    const Eigen::VectorXd amax_cmd = amax * 0.8;
    const Eigen::VectorXd jmax_cmd = jmax * 0.9;
    // -------------------------------
    // 关节零位偏置（非常关键）
    //.1EtherCAT
    // 方向已根据测试标定对齐到“示教器正方向”（J2/J3/J5 翻转）
    // 后面增加周期同步函数
    // 2.机械臂对象
    Eigen::VectorXd k_weight(6); // 忽略
    k_weight << 1.5, 1.5, 1.5, 1.0, 1.0, 1.0;
    Eigen::VectorXd k_a(6);
    k_a << 0.31208, 1.15051, 0.23272, 0, 0, 0;
    Eigen::VectorXd k_d(6);
    k_d << 0.701, 0, 0, 2.06451, 0, 0.17750;

    Eigen::Matrix4d base_to_station = Eigen::Matrix4d::Identity();
    Eigen::Matrix4d tool_to_wrist = Eigen::Matrix4d::Identity(); // 根据实际情况设置
    RobotArm arm(
        RobotArmType::intersect_6R,
        RotationRepresentationType::fixed_angle_xyz,
        dt,
        k_weight, k_a, k_d,
        qmax, qmin,
        vmax,
        base_to_station,
        tool_to_wrist);

    arm.Set_Joint_Speed_Limit(vmax_cmd);

    arm.Set_Joint_Accel_Limit(amax_cmd);
    arm.Set_Joint_Jerk_Limit(jmax_cmd);  
    if (!arm.Load_URDF(urdf_path, "tool0"))
    {
        std::cerr << "[SIMDIAG] Load_URDF failed: " << urdf_path << std::endl;
        return -1;
    } // URDF
    if (std::getenv("RUN_SIMDIAG"))
    { // 验证URDF
        // In offline diagnostics, force line-buffer-like behavior so redirected logs
        // show progress immediately instead of appearing frozen.
        std::cout.setf(std::ios::unitbuf);
        std::cerr.setf(std::ios::unitbuf);

        if (!arm.Load_URDF(urdf_path, "tool0"))
        {
            std::cerr << "[SIMDIAG] Load_URDF failed: " << urdf_path << std::endl;
            return -1;
        }
        // offset (shared with online path)
        Eigen::VectorXd q_offset = offset;//注意，这里图方便
        Eigen::VectorXd q_sign = joint_sign;
        arm.Set_Joint_Angle_Offset(q_offset);
        arm.Set_Joint_Angle_Sign(q_sign);
        {
            const char* backend_env = std::getenv("SIMDIAG_TIME_BACKEND");
            std::string backend_name = backend_env ? std::string(backend_env) : std::string("ruckig");
            std::transform(backend_name.begin(), backend_name.end(), backend_name.begin(),
                           [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
            if (backend_name == "quintic") {
                arm.Set_Time_Parameterization_Backend(robot::TimeParameterizationBackend::Quintic);
                std::cout << "[SIMDIAG] time_backend=quintic\n";
            } else if (backend_name == "septic") {
                arm.Set_Time_Parameterization_Backend(robot::TimeParameterizationBackend::Septic);
                std::cout << "[SIMDIAG] time_backend=septic\n";
            } else {
                arm.Set_Time_Parameterization_Backend(robot::TimeParameterizationBackend::Ruckig);
                std::cout << "[SIMDIAG] time_backend=ruckig\n";
            }
        }
        {
            const char* knot_vel_env = std::getenv("SIMDIAG_RUCKIG_KNOT_VELOCITY");
            if (knot_vel_env) {
                const bool enable_knot_velocity =
                    (!std::strcmp(knot_vel_env, "1") || !std::strcmp(knot_vel_env, "true") ||
                     !std::strcmp(knot_vel_env, "TRUE") || !std::strcmp(knot_vel_env, "yes"));
                arm.Set_Ruckig_Knot_Velocity_Experiment(enable_knot_velocity);
                std::cout << "[SIMDIAG] ruckig_knot_velocity=" << (enable_knot_velocity ? 1 : 0) << "\n";
            } else {
                std::cout << "[SIMDIAG] ruckig_knot_velocity=cfg_default\n";
            }
        }
        // Keep offline replay consistent with the runtime chain so simdiag can observe post-VAJ smoothing.
        arm.Enable_Post_VAJ_Limiter(true);
        // choose q0 (HW space). Prefer explicit env, otherwise use a safe non-singular default.
        Eigen::VectorXd q0(6);
        q0 << 0.2, -1.1, -0.9, 0.4, 1.0, 0.5; // default reachable working pose for offline planning tests
        std::string q0_source = "default_home";
        {
            Eigen::VectorXd tmp;
            auto deg_to_rad_inplace = [](Eigen::VectorXd &v){
                for (int i = 0; i < 6; ++i) v[i] = v[i] * (M_PI / 180.0);
            };

            // New explicit envs (recommended)
            if (ParseEnvVector6("SIMDIAG_Q0_HW_RAD", tmp)) { q0 = tmp; q0_source = "SIMDIAG_Q0_HW_RAD"; }
            else if (ParseEnvVector6("SIMDIAG_Q0_HW_DEG", tmp)) { deg_to_rad_inplace(tmp); q0 = tmp; q0_source = "SIMDIAG_Q0_HW_DEG"; }
            else if (ParseEnvVector6("SIMDIAG_Q0_MODEL_RAD", tmp)) { q0 = arm.ModelToHw(tmp); q0_source = "SIMDIAG_Q0_MODEL_RAD"; }
            else if (ParseEnvVector6("SIMDIAG_Q0_MODEL_DEG", tmp)) { deg_to_rad_inplace(tmp); q0 = arm.ModelToHw(tmp); q0_source = "SIMDIAG_Q0_MODEL_DEG"; }

            // Legacy compatibility
            else if (ParseEnvVector6("SIMDIAG_Q0_RAD", tmp)) { q0 = tmp; q0_source = "SIMDIAG_Q0_RAD"; }
            else if (ParseEnvVector6("SIMDIAG_Q0_DEG", tmp)) { deg_to_rad_inplace(tmp); q0 = tmp; q0_source = "SIMDIAG_Q0_DEG"; }
        }
        std::cout << "[SIMDIAG] q0_source=" << q0_source << "\n";
        arm.Reset_Position_Control(q0);
        // target pose
        Eigen::VectorXd target(6);
        Eigen::VectorXd target_q_hw(6);
        Eigen::VectorXd pose0 = arm.Where_Is_Tool(q0);
        Eigen::VectorXd pose1 = pose0;
        Eigen::VectorXd q_target_default(6);
        q_target_default << 0.24, -1.14, -0.86, 0.42, 0.98, 0.52;
        pose1 = arm.Where_Is_Tool(q_target_default);
        if (ParseEnvVector6("SIMDIAG_TARGET_Q_HW_RAD", target_q_hw))
            pose1 = arm.Where_Is_Tool(target_q_hw);
        else if (ParseEnvVector6("SIMDIAG_TARGET_POSE", target))
            pose1 = target;
        SimDiag::Config cfg;
        cfg.dt = dt;
        cfg.max_steps = 6000;
        const bool ab_compare = (std::getenv("SIMDIAG_AB_COMPARE") != nullptr);
        const char* csv_env = std::getenv("SIMDIAG_CSV_PATH");
        cfg.csv_path = csv_env ? std::string(csv_env)
                               : RuntimeOutputPath(ab_compare ? "simdiag_ab.csv" : "simdiag_movel.csv");
        cfg.run_golden_selftest = true;
        cfg.fk_mdh_regress = true;

        SimDiag::Case cs;
        cs.name = "early_simdiag";
        cs.q_start_hw = q0;
        cs.q_goal_hw = target_q_hw.size() == 6 ? target_q_hw : q_target_default;
        cs.tool_pose_target = pose1;
        cs.q_offset_hw_to_model = q_offset;
        std::cout << "[SIMDIAG] q0(hw)=" << q0.transpose() << "\n";
        std::cout << "[SIMDIAG] q_offset(hw->model)=" << q_offset.transpose() << "\n";
        std::cout << "[SIMDIAG] target_pose=" << pose1.transpose() << "\n";

        std::cout << "Target pose: " << pose1.transpose() << "\n";

        // 检查当前工作空间大致范围（你可以手动测几个点）
        Eigen::VectorXd q_home(6);
        q_home << 0, -0.8, -1.2, 0, 1.57, 0;
        std::cout << "Home pose: " << arm.Where_Is_Tool(q_home).transpose() << "\n";
        if (ab_compare) {
            std::remove(cfg.csv_path.c_str());
            std::cout << "[SIMDIAG] ab_compare=1 csv_path=" << cfg.csv_path << "\n";
            arm.Set_Time_Parameterization_Backend(robot::TimeParameterizationBackend::Quintic);
            std::cout << "[SIMDIAG] time_backend=quintic\n";
            (void)SimDiag::RunOne(arm, cfg, cs);
            arm.Set_Time_Parameterization_Backend(robot::TimeParameterizationBackend::Ruckig);
            std::cout << "[SIMDIAG] time_backend=ruckig\n";
            (void)SimDiag::RunOne(arm, cfg, cs);
        } else {
            (void)SimDiag::RunOne(arm, cfg, cs);
        }
        return 0;
    }

    EtherCATMaster ec({ {MotorOperationMode::cyclic_synchronous_position, -1, 193.6906, 131072, 106283},
                   {MotorOperationMode::cyclic_synchronous_position, 1, 192.5985, 131072, -6129175},
                   {MotorOperationMode::cyclic_synchronous_position, -1, 185.0494, 131072, -3469661},
                   {MotorOperationMode::cyclic_synchronous_position, -1, 158.4800, 131072, 134646},
                   {MotorOperationMode::cyclic_synchronous_position, 1, 136.01, 131072, -4353078},
                   {MotorOperationMode::cyclic_synchronous_position, 1, 126.0226, 131072, -5796939} });

  {
      unsigned hc = std::thread::hardware_concurrency();
      if (hc == 0)
          hc = 1;
      const int ecat_cpu = clamp_cpu_index_sched(getenv_int_sched("ECAT_RT_CPU", (int)hc - 1));
      ec.Set_RT_CPU_Affinity(ecat_cpu);
      std::cout << "[main] ECAT_RT_CPU=" << ecat_cpu << "\n";
  }

  {
      // Startup wait is behavior-compatible by default (wait until init_complete).
      // Optional debug/timeout can be enabled explicitly via env vars:
      //   ROBOT_INIT_WAIT_DEBUG=1
      //   ROBOT_INIT_WAIT_TIMEOUT_S=20
      auto getenv_bool_local = [](const char* key, bool defv) {
          const char* value = std::getenv(key);
          if (!value || !*value) return defv;
          return !std::strcmp(value, "1") || !std::strcmp(value, "true") ||
                 !std::strcmp(value, "TRUE") || !std::strcmp(value, "yes") ||
                 !std::strcmp(value, "YES");
      };
      auto getenv_double_local = [](const char* key, double defv) {
          const char* value = std::getenv(key);
          if (!value || !*value) return defv;
          try { return std::stod(std::string(value)); } catch (...) { return defv; }
      };
      const bool init_wait_debug = getenv_bool_local("ROBOT_INIT_WAIT_DEBUG", false);
      const double init_wait_timeout_s = std::max(0.0, getenv_double_local("ROBOT_INIT_WAIT_TIMEOUT_S", 0.0));
      const auto t_wait0 = std::chrono::steady_clock::now();
      auto t_last_log = t_wait0 - std::chrono::seconds(1);
      while (!g_stop_requested.load() && !ec.Get_init_complete_flag())
      {
          std::this_thread::sleep_for(std::chrono::milliseconds(200));
          if (init_wait_debug)
          {
              const auto now = std::chrono::steady_clock::now();
              const double elapsed_s = std::chrono::duration<double>(now - t_wait0).count();
              if (now - t_last_log >= std::chrono::seconds(1))
              {
                  t_last_log = now;
                  const bool pdo_ready = ec.Is_Process_Data_Ready();
                  const bool has_fault = ec.Has_Fault();
                  const int fault_axis = ec.Last_Fault_Axis();
                  EtherCATMaster::CommFaultDiagnosis fault_diag{};
                  const bool fault_diag_ok = ec.Get_Comm_Fault_Diagnosis(fault_diag);
                  const char* fault_cause_text = EtherCATMaster::CommFaultCauseToString(
                      fault_diag_ok ? fault_diag.cause : EtherCATMaster::CommFaultCause::unknown);
                  std::cout << "[main:init_wait] elapsed_s=" << elapsed_s
                            << " pdo_ready=" << (pdo_ready ? 1 : 0)
                            << " init_complete=" << (ec.Get_init_complete_flag() ? 1 : 0)
                            << " has_fault=" << (has_fault ? 1 : 0)
                            << " fault_axis=" << fault_axis
                            << " cause=" << fault_cause_text << "\n";
              }
          }
          if (init_wait_timeout_s > 0.0)
          {
              const auto now = std::chrono::steady_clock::now();
              const double elapsed_s = std::chrono::duration<double>(now - t_wait0).count();
              if (elapsed_s > init_wait_timeout_s)
              {
                  std::cerr << "[main] init timeout: EtherCAT not ready after " << init_wait_timeout_s << "s.\n";
                  return -2;
              }
          }
      }
  }

  const auto getenv_double_main = [](const char* key, double defv) {
      const char* value = std::getenv(key);
      if (!value || !*value) return defv;
      try { return std::stod(std::string(value)); } catch (...) { return defv; }
  };
  const auto getenv_int_main = [](const char* key, int defv) {
      const char* value = std::getenv(key);
      if (!value || !*value) return defv;
      try { return std::stoi(std::string(value)); } catch (...) { return defv; }
  };
  const auto getenv_bool_main = [](const char* key, bool defv) {
      const char* value = std::getenv(key);
      if (!value || !*value) return defv;
      return !std::strcmp(value, "1") || !std::strcmp(value, "true") ||
             !std::strcmp(value, "TRUE") || !std::strcmp(value, "yes") ||
             !std::strcmp(value, "YES");
  };
  {
      unsigned hc = std::thread::hardware_concurrency();
      if (hc == 0)
          hc = 1;
      const int ecat_cpu = clamp_cpu_index_sched(getenv_int_main("ECAT_RT_CPU", (int)hc - 1));
      int ctrl_cpu = clamp_cpu_index_sched(getenv_int_main("ROBOT_CTRL_RT_CPU", (hc >= 2) ? (int)hc - 2 : 0));
      if ((int)hc > 1 && ctrl_cpu == ecat_cpu)
          ctrl_cpu = (ctrl_cpu == 0) ? 1 : (ctrl_cpu - 1);
      const int main_cpu_env = getenv_int_main("ROBOT_MAIN_CPU", -1);
      const int main_cpu = pick_background_cpu_sched(main_cpu_env, ecat_cpu, ctrl_cpu);

      cpu_set_t cpuset;
      CPU_ZERO(&cpuset);
      CPU_SET(main_cpu, &cpuset);
      const int aff_rc = pthread_setaffinity_np(pthread_self(), sizeof(cpu_set_t), &cpuset);
      if (aff_rc == 0)
      {
          std::cout << "[main] ROBOT_MAIN_CPU=" << main_cpu
                    << " ROBOT_CTRL_RT_CPU=" << ctrl_cpu
                    << " ECAT_RT_CPU=" << ecat_cpu << "\n";
      }
      else
      {
          std::cerr << "[main] warning: set main cpu affinity failed: "
                    << std::strerror(aff_rc) << "\n";
      }
  }

  // Preserve planner setpoint fidelity by default on preplanned motions.
  // Deadband/shaper remain available as explicit opt-in diagnostics.
  const int rt_target_deadband = std::max(0, getenv_int_main("RT_TARGET_DEADBAND_COUNTS", 0));
  const bool rt_enable_command_shaper = getenv_bool_main("RT_ENABLE_COMMAND_SHAPER", false);
  // Jog stream already has RT-side shaping; keep EtherCAT-side jog profile as transparent as possible.
  const int rt_jog_target_deadband = std::max(0, getenv_int_main("RT_JOG_TARGET_DEADBAND_COUNTS", 0));
  const bool rt_jog_enable_command_shaper = getenv_bool_main("RT_JOG_ENABLE_COMMAND_SHAPER", false);
  const double rt_shaper_v_scale = std::max(0.05, std::min(1.0, getenv_double_main("RT_SHAPER_VEL_SCALE", 0.70)));
  const double rt_shaper_a_scale = std::max(0.05, std::min(1.0, getenv_double_main("RT_SHAPER_ACCEL_SCALE", 0.55)));
  const double rt_shaper_j_scale = std::max(0.02, std::min(1.0, getenv_double_main("RT_SHAPER_JERK_SCALE", 0.35)));
  const Eigen::VectorXd rt_shaper_vmax = vmax_cmd * rt_shaper_v_scale;
  const Eigen::VectorXd rt_shaper_amax = amax_cmd * rt_shaper_a_scale;
  const Eigen::VectorXd rt_shaper_jmax = jmax_cmd * rt_shaper_j_scale;

  ec.Set_Target_Deadband_Counts(rt_target_deadband);
  ec.Enable_CSP_Ack_Gating(false);    // 先关掉，确认驱动 bit12 语义后再开
  ec.Set_Joint_Command_Limits(rt_shaper_vmax, rt_shaper_amax, rt_shaper_jmax);
  ec.Enable_Command_Shaper(rt_enable_command_shaper);
    arm.Set_Joint_Angle_Offset(offset);
    arm.Set_Joint_Angle_Sign(joint_sign);
    Eigen::VectorXd qmin_model(6), qmax_model(6);
    for (int i = 0; i < 6; ++i)
    {
        const double qa = joint_sign[i] * qmin[i] + offset[i];
        const double qb = joint_sign[i] * qmax[i] + offset[i];
        qmin_model[i] = std::min(qa, qb);
        qmax_model[i] = std::max(qa, qb);
    }
    std::cout << "[main] joint_limit_hw_qmin=" << qmin.transpose() << "\n";
    std::cout << "[main] joint_limit_hw_qmax=" << qmax.transpose() << "\n";
    std::cout << "[main] joint_limit_model_qmin=" << qmin_model.transpose() << "\n";
    std::cout << "[main] joint_limit_model_qmax=" << qmax_model.transpose() << "\n";
    // 定义机器人工具坐标系
    // Eigen::VectorXd q_TCP2Tool(6);
    // q_TCP2Tool << 0, 0, 0, 0, deg2rad(90), 0;
    // arm.Set_tool_to_wrist_pose(q_TCP2Tool);

    // arm.Set_Cartesian_Tolerances(5e-4, 3e-4);     // 0.5mm, 3e-4rad (self-proof)
    std::cout << "[main][IKCFG] eps_pos=" << arm.Get_IK_Eps_Pos()
              << " eps_rot=" << arm.Get_IK_Eps_Rot() << std::endl;

    // Single source of truth for planner TCP linear limit.
    // Keep default aligned with acceptance protocol (20% => 0.015 m/s).
    const double hmi_tcp_vmax = std::clamp(getenv_double_main("HMI_TCP_VMAX_M_S", 0.075), 0.01, 1.0);
    const double hmi_tcp_wmax = 1.0;
    const double hmi_tcp_amax = 1.0;
    const double hmi_tcp_jmax = 10.0;
    const double hmi_base_delta_max_m = std::max(0.005, getenv_double_main("HMI_BASE_DELTA_MAX_M", 0.50));
    const double hmi_base_delta_max_rad = std::max(0.01, getenv_double_main("HMI_BASE_DELTA_MAX_RAD", 0.08));
    const double hmi_base_delta_deadband_m =
        std::clamp(getenv_double_main("HMI_BASE_DELTA_DEADBAND_M", 5e-4), 0.0, 0.01);
    const double hmi_base_delta_deadband_rad =
        std::clamp(getenv_double_main("HMI_BASE_DELTA_DEADBAND_RAD", 1e-4), 0.0, 0.01);
    // TOOL-local increment limits (case103). Keep independent from BASE limits.
    const double hmi_tool_delta_max_m =
        std::max(0.005, getenv_double_main("HMI_TOOL_DELTA_MAX_M", hmi_base_delta_max_m));
    const double hmi_tool_delta_max_rad =
        std::max(0.01, getenv_double_main("HMI_TOOL_DELTA_MAX_RAD", 0.35));
    const double hmi_tool_delta_deadband_m =
        std::clamp(getenv_double_main("HMI_TOOL_DELTA_DEADBAND_M", hmi_base_delta_deadband_m), 0.0, 0.01);
    const double hmi_tool_delta_deadband_rad =
        std::clamp(getenv_double_main("HMI_TOOL_DELTA_DEADBAND_RAD", hmi_base_delta_deadband_rad), 0.0, 0.01);
    // Case102 now routes through the shared MoveL chain only. Keep only
    // base-delta safety bounds in main and remove legacy case102 strategy knobs.
    const uint64_t hmi_state_jog_active_timeout_ms = static_cast<uint64_t>(
        std::max(600, getenv_int_main("HMI_STATE_JOG_ACTIVE_TIMEOUT_MS", 2500)));
    // HMI preview camera:
    // keep disabled by default to avoid runtime SDK probing impact on motion/EtherCAT.
    // enable explicitly with HMI_PREVIEW_ENABLE=1 when needed.
    const bool hmi_preview_enable = getenv_bool_main("HMI_PREVIEW_ENABLE", false);
    const int hmi_preview_retry_base_s = std::clamp(getenv_int_main("HMI_PREVIEW_RETRY_BASE_S", 30), 3, 600);
    const int hmi_preview_retry_max_s = std::clamp(getenv_int_main("HMI_PREVIEW_RETRY_MAX_S", 300),
                                                   hmi_preview_retry_base_s, 3600);
    const int hmi_preview_max_retries = std::clamp(getenv_int_main("HMI_PREVIEW_MAX_RETRIES", 3), 0, 1000);
    // By default, do not probe preview camera while EtherCAT has reached ready/enabled state.
    const bool hmi_preview_allow_when_ecat_ready = getenv_bool_main("HMI_PREVIEW_ALLOW_WHEN_ECAT_READY", false);
    // Hand-eye runtime gate: use manual default by default; opt-in latest dataset with env.
    const bool vision_handeye_load_latest = getenv_bool_main("VISION_HAND_EYE_LOAD_LATEST", false);
    const bool vision_handeye_force_apply = getenv_bool_main("VISION_HAND_EYE_FORCE_APPLY", false);
    const double vision_handeye_max_translation_rmse_mm = std::max(
        0.1, getenv_double_main("VISION_HAND_EYE_MAX_TRANS_RMSE_MM", 5.0));
    const double vision_handeye_max_rotation_rmse_deg = std::max(
        0.01, getenv_double_main("VISION_HAND_EYE_MAX_ROT_RMSE_DEG", 0.5));
    const char* vision_handeye_data_dir_env = std::getenv("VISION_HAND_EYE_DATA_DIR");
    const std::filesystem::path vision_handeye_data_dir =
        (vision_handeye_data_dir_env && vision_handeye_data_dir_env[0] != '\0')
            ? std::filesystem::path(vision_handeye_data_dir_env)
            : std::filesystem::path("handeye_calibration/data");
    const int case10010_recognize_times =
        std::clamp(getenv_int_main("CASE10010_RECOGNIZE_TIMES", 3), 1, 10);
    const int case10010_vision_wait_ms =
        std::clamp(getenv_int_main("CASE10010_VISION_WAIT_MS", 4000), 200, 20000);
    const double case10010_depth_distance_m =
        std::clamp(getenv_double_main("CASE10010_DEPTH_DISTANCE_M", 2.0), 0.05, 5.0);
    const double case10010_depth_sign =
        (getenv_double_main("CASE10010_DEPTH_SIGN", -1.0) >= 0.0) ? 1.0 : -1.0;
    const bool case10010_require_final_round_ok =
        getenv_bool_main("CASE10010_REQUIRE_FINAL_ROUND_OK", false);
    const double case103_rot_fallback_trans_eps_m =
        std::clamp(getenv_double_main("CASE103_ROT_FALLBACK_TRANS_EPS_M", 0.002), 1e-5, 0.05);
    const double case103_rot_fallback_max_dq_rad =
        std::clamp(getenv_double_main("CASE103_ROT_FALLBACK_MAX_DQ_RAD", 1.6), 0.1, 3.14);
    const double case10020_dx_base_m = getenv_double_main("CASE10020_DX_BASE_M", -1.0);
    const Eigen::VectorXd case10030_target_pose =
        (Eigen::VectorXd(6) << 0.933, 1.749, 0.902, 1.25347, -0.406505, 1.1497).finished();
    arm.Set_Cartesian_TCP_Speed_Limits(hmi_tcp_vmax, hmi_tcp_wmax);
    arm.Enable_Cartesian_TCP_Speed_Limit(true);
    const double init_speed_scale = 0.2;
    const double init_acc_scale = std::max(0.35, std::pow(init_speed_scale, 0.70));
    const double init_jerk_scale = std::max(0.30, std::pow(init_speed_scale, 0.55));
    arm.Set_Joint_Speed_Limit(vmax_cmd * init_speed_scale);
    arm.Set_Cartesian_TCP_Limits(hmi_tcp_vmax * init_speed_scale,
                                 hmi_tcp_amax * init_acc_scale,
                                 hmi_tcp_jmax * init_jerk_scale);
    arm.Set_Joint_Accel_Limit(amax_cmd * init_acc_scale);
    arm.Set_Joint_Jerk_Limit(jmax_cmd * init_jerk_scale);
    arm.Enable_Post_VAJ_Limiter(true);
    ec.Set_Joint_Command_Limits(rt_shaper_vmax, rt_shaper_amax, rt_shaper_jmax);
    // arm.Set_Cartesian_IK_Solver_Params(60, 1e-3); // 更多迭代，更宽松容差
    // Keep main-path IK consistent with the solver's bounded-damping design.
    arm.Set_DLS_Lambda_Range(1e-6, 2.0);
    arm.Set_DLS_Lambda_Cap(2.0);
    arm.Set_Cartesian_IK_Gain(0.6);
    arm.Set_Cartesian_IK_Solver_Params(400, 5e-4, 2e-3);

    arm.Set_Singularity_SigmaMin_Threshold(6e-2); // 真机 MoveL 前更早触发脱奇异
    arm.Set_Cartesian_Tolerances(2e-3, 2e-3);
    std::cout << "[main][IKCFG] eps_pos=" << arm.Get_IK_Eps_Pos()
              << " eps_rot=" << arm.Get_IK_Eps_Rot() << std::endl;

    // arm.Set_IK_Refine_Params(3, 1e-2);          // 3步DLS修正，lambda=0.01
    arm.Set_CartPlan_Log(true, 3); // 日志
    Eigen::VectorXd q0 = Eigen::VectorXd::Zero(6);
    {
        const auto t0 = std::chrono::steady_clock::now();
        while (!g_stop_requested.load())
        {
            q0 = ec.Get_Joint_Angle();
            std::cerr << "[main] current angle feedback: q0.size=" << q0.size();
            if (q0.size() == 6)
                std::cerr << " q0=" << q0.transpose();
            std::cerr << std::endl;
            if (q0.size() == 6 && q0.allFinite())
                break;
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
            if (std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() > 2.0)
            {
                std::cerr << "[main] timeout waiting valid joint feedback. q0.size=" << q0.size() << std::endl;
                break;
            }
        }
    }
    arm.Reset_Position_Control(q0);
    // ========== 启动实时控制线程（周期=dt，与 EtherCAT CSP 周期一致） ==========
    std::cout << "EC patch = " << ec.Get_Patch_Version() << "\n";
    ControlContext ctx{&ec, &arm};
    std::thread ctrl_thread(control_loop_rt, ctx);
    std::thread kb_abort_thread(keyboard_abort_loop, ctx);
    // Web HMI (non-RT): must not touch RT loop directly.
    {
        std::thread hmi_thread = StartUiHttpServer(/*port=*/8080);
        hmi_thread.detach();
    }
    std::cout << "The Robot has been initialized .\n";
    // 3.相机（沿用 camera_test 的 6D 识别链路）
    const Eigen::Matrix4d vision_intrinsic =
        (Eigen::Matrix4d() << 969.473, 0, 794.392 - 208, 0,
                              0, 962.493, 625.606 - 8, 0,
                              0, 0, 1, 0,
                              0, 0, 0, 1)
            .finished();
    const Eigen::VectorXd vision_default_tool_to_camera_pose =
        (Eigen::VectorXd(6) << -0.817503, 1.62388, 1.04981, -2.51818, -1.01239, 1.07044).finished();
    Eigen::Matrix4d vision_extrinsic_runtime = PoseVecToMatrix(vision_default_tool_to_camera_pose);
    std::ostringstream vision_extrinsic_oss;
    vision_extrinsic_oss << "manual tool_to_camera_pose_xyzrpy="
                         << vision_default_tool_to_camera_pose.transpose();
    std::string vision_extrinsic_summary = vision_extrinsic_oss.str();
    if (vision_handeye_load_latest)
    {
        const HandEyeRuntimeCandidate latest_candidate = LoadLatestHandEyeCandidate(
            vision_handeye_data_dir,
            vision_handeye_max_translation_rmse_mm,
            vision_handeye_max_rotation_rmse_deg);
        if (!latest_candidate.found)
        {
            std::cout << "[VISION] latest hand-eye not loaded: " << latest_candidate.reason
                      << " | fallback=manual_default\n";
        }
        else
        {
            std::cout << "[VISION] latest hand-eye candidate: dir=" << latest_candidate.dataset_dir
                      << " accepted_samples=" << latest_candidate.metrics.accepted_samples
                      << " t_rmse_mm=" << latest_candidate.metrics.translation_rmse_mm
                      << " r_rmse_deg=" << latest_candidate.metrics.rotation_rmse_deg
                      << " gate=(<= " << vision_handeye_max_translation_rmse_mm
                      << " mm, <= " << vision_handeye_max_rotation_rmse_deg << " deg)"
                      << " pass=" << (latest_candidate.pass_quality_gate ? 1 : 0)
                      << " force_apply=" << (vision_handeye_force_apply ? 1 : 0)
                      << "\n";
            if (latest_candidate.pass_quality_gate || vision_handeye_force_apply)
            {
                vision_extrinsic_runtime = latest_candidate.T_tool_to_camera;
                vision_extrinsic_summary =
                    "latest hand-eye from " + latest_candidate.dataset_dir.string();
            }
        }
    }
    std::cout << "[VISION] using hand-eye calibration: " << vision_extrinsic_summary << std::endl;

    auto shape_recognition = std::make_unique<ShapeRecognition>(vision_intrinsic, vision_extrinsic_runtime, 4.5, 0.55);
    std::unique_ptr<LuminWaveD3CRGBD> vision_camera;
    std::unique_ptr<OnnxRuntimeYOLO> vision_detector;
    std::unique_ptr<LuminWaveD3CRGBD> hmi_preview_camera;
    auto hmi_preview_last_frame = std::chrono::steady_clock::now() - std::chrono::seconds(1);
    auto hmi_preview_retry_after = std::chrono::steady_clock::now();
    VisionRuntimeState vision_state;
    bool vision_done = false;
    auto vision_start = std::chrono::steady_clock::now();
    Eigen::VectorXd recognise_pose_cache = Eigen::VectorXd::Zero(6);
    Eigen::VectorXd Vision_Result_pose = Eigen::VectorXd::Zero(6); // 用于存储识别位置
    bool recognise_pose_valid = false;

    std::cout << "The PLC communication is initializng .\n";
    // 4.PLC

    PLCCommWorker::Config plc_cfg;
    plc_cfg.server_ip = "192.168.2.88"; // 注意设置
    plc_cfg.server_port = 502;
    plc_cfg.read_reg_addr = 1510; // 交互地址
    plc_cfg.read_reg_nb = 1;
    plc_cfg.cycle = std::chrono::milliseconds(32);
    plc_cfg.enable_watchdog = true;
    plc_cfg.watchdog_coil_addr = 1000;
    plc_cfg.watchdog_period = std::chrono::milliseconds(200); // 200ms比100ms好
    plc_cfg.watchdog_value = 1;
    plc_cfg.response_timeout = {1, 0};
    plc_cfg.byte_timeout = {0, 200000};
    plc_cfg.mode_invalid = -1;

    PLCCommWorker plc_worker(plc_cfg);
    plc_worker.Start();
    auto try_compute_tool_pose = [&](const Eigen::VectorXd& q_hw,
                                     Eigen::VectorXd* pose_out,
                                     const char* tag) -> bool {
        const char* label = (tag && tag[0] != '\0') ? tag : "unknown";
        if (pose_out == nullptr)
            return false;
        if (q_hw.size() != 6 || !q_hw.allFinite())
        {
            std::cerr << "[fk][" << label << "] invalid q_hw, size=" << q_hw.size() << "\n";
            return false;
        }
        try
        {
            Eigen::VectorXd pose_local = arm.Where_Is_Tool(q_hw);
            if (pose_local.size() != 6 || !pose_local.allFinite())
            {
                std::cerr << "[fk][" << label << "] invalid pose output, size=" << pose_local.size() << "\n";
                return false;
            }
            *pose_out = pose_local;
            return true;
        }
        catch (const std::exception& e)
        {
            std::cerr << "[fk][" << label << "] exception: " << e.what() << "\n";
            return false;
        }
    };
    auto cmdstart = std::chrono::steady_clock::now();
    // 记录“本次指令开始时刻”的关节角（用于监控/调试）
    Eigen::VectorXd q_current = Eigen::VectorXd::Zero(6);
    q_current = ec.Get_Joint_Angle();
    std::cout << "[main]Current Joint Angle: " << q_current.transpose() << std::endl;
    Eigen::VectorXd q_Target = Eigen::VectorXd::Zero(6);
    q_Target = q_current;

    Eigen::VectorXd pose = Eigen::VectorXd::Zero(6);
    (void)try_compute_tool_pose(q_current, &pose, "startup");
    std::cout << "[main]Current tool pose: " << pose.transpose() << std::endl;
    Eigen::VectorXd p_Target = Eigen::VectorXd::Zero(6);
    p_Target = pose;

    bool ok;
    int fault_hold_ms = 0;
    bool fault_persistent_latched = false;
    int fault_reported_axis = std::numeric_limits<int>::min();

    /// 定义各操作点：
    /*1.保护盖插入位：ANGLE_CAP_END\
    Current angle:   1.58003   1.19636 -0.691281  -1.52534   1.59452  -1.83093

    Current tool pose: -0.0214189    2.07542 -0.0677283   0.805652 -0.0427505    3.12252
*/
    ////////////////////////////////////////////////////////////////////////////////////////
    // 防护盖存储位
    Eigen::VectorXd ANGLE_CAP_END(6);
    Eigen::VectorXd POSE_CAP_END(6);
    Eigen::VectorXd ANGLE_CAP_START(6);
    Eigen::VectorXd POSE_CAP_START(6);
    Eigen::VectorXd ANGLE_CAP_READY(6);
    Eigen::VectorXd POSE_CAP_READY(6);
    ANGLE_CAP_END << 1.58421, 1.19619, -0.691226, -1.5296, 1.58977, -1.831;
    ANGLE_CAP_START << 1.44525, 1.19517, -0.648411, -1.59058, 1.67239, -1.80487;
    ANGLE_CAP_READY << 1.18799, 1.09815, -0.548163, -1.81311, 1.80569, -1.81911;
    POSE_CAP_END = arm.Where_Is_Tool(ANGLE_CAP_END);
    POSE_CAP_START = arm.Where_Is_Tool(ANGLE_CAP_START);
    POSE_CAP_READY = arm.Where_Is_Tool(ANGLE_CAP_READY);
    /////////////////////////////////////////////////////////////////////////////
    // 防护盖装配位
    Eigen::VectorXd ANGLE_CAPASSEMBLY_END(6);
    Eigen::VectorXd POSE_CAPASSEMBLY_END(6);
    Eigen::VectorXd ANGLE_CAPASSEMBLY_START(6);
    Eigen::VectorXd POSE_CAPASSEMBLY_START(6);
    Eigen::VectorXd ANGLE_CAPASSEMBLY_READY(6);
    Eigen::VectorXd POSE_CAPASSEMBLY_READY(6);
    ANGLE_CAPASSEMBLY_END << 1.35309, 0.953062, -0.857888, -1.65986, 1.78837, -2.24256;
    ANGLE_CAPASSEMBLY_START << 1.24663, 0.957946, -0.850596, -1.67531, 1.79599, -2.22228;
    ANGLE_CAPASSEMBLY_READY << 1.12569, 0.926882, -0.695462, -1.93467, 1.73288, -2.13609;
    POSE_CAPASSEMBLY_END = arm.Where_Is_Tool(ANGLE_CAPASSEMBLY_END);
    POSE_CAPASSEMBLY_START = arm.Where_Is_Tool(ANGLE_CAPASSEMBLY_START);
    POSE_CAPASSEMBLY_READY = arm.Where_Is_Tool(ANGLE_CAPASSEMBLY_READY);
    /////////////////////////////////////////////////////////////////////////////////////////////
    // 耦合器
    Eigen::VectorXd ANGLE_CONNECTOR_END(6);
    Eigen::VectorXd POSE_CONNECTOR_END(6);
    Eigen::VectorXd ANGLE_CONNECTOR_START(6);
    Eigen::VectorXd POSE_CONNECTOR_START(6);
    Eigen::VectorXd ANGLE_CONNECTOR_READY(6);
    Eigen::VectorXd POSE_CONNECTOR_READY(6);
    // ANGLE_CONNECTOR_END <<  1.58421  , 1.19619, -0.691226 ,  -1.5296,   1.58977 ,   -1.831;
    // ANGLE_CONNECTOR_START << 1.44525, 1.19517, -0.648411, -1.59058, 1.67239, -1.80487;
    // ANGLE_CONNECTOR_READY <<1.18799 ,  1.09815 ,-0.548163,  -1.81311 ,  1.80569,  -1.81911;
    POSE_CONNECTOR_END = arm.Where_Is_Tool(ANGLE_CONNECTOR_END);
    POSE_CONNECTOR_START = arm.Where_Is_Tool(ANGLE_CONNECTOR_START);
    POSE_CONNECTOR_READY = arm.Where_Is_Tool(ANGLE_CONNECTOR_READY);
    Eigen::VectorXd ANGLE_CONNECTORASSEMBLY_END(6);
    Eigen::VectorXd POSE_CONNECTORASSEMBLY_END(6);
    Eigen::VectorXd ANGLE_CONNECTORASSEMBLY_START(6);
    Eigen::VectorXd POSE_CONNECTORASSEMBLY_START(6);
    Eigen::VectorXd ANGLE_CONNECTORASSEMBLY_READY(6);
    Eigen::VectorXd POSE_CONNECTORASSEMBLY_READY(6);
    // ANGLE_CONNECTORASSEMBLY_END << 1.35309,  0.953062 ,-0.857888 , -1.65986 ,  1.78837 , -2.24256;
    // ANGLE_CONNECTORASSEMBLY_START << 1.24663,  0.957946, -0.850596,  -1.67531,   1.79599,  -2.22228;
    // ANGLE_CONNECTORASSEMBLY_READY <<1.12569,  0.926882 ,-0.695462 , -1.93467,   1.73288 , -2.13609;
    POSE_CONNECTORASSEMBLY_END = arm.Where_Is_Tool(ANGLE_CONNECTORASSEMBLY_END);
    POSE_CONNECTORASSEMBLY_START = arm.Where_Is_Tool(ANGLE_CONNECTORASSEMBLY_START);
    POSE_CONNECTORASSEMBLY_READY = arm.Where_Is_Tool(ANGLE_CONNECTORASSEMBLY_READY);
    std::cout << "Entering the Status Machine.\n";
    static bool completion_sent = false;
    int VisionTestCounter = 0;

    // Eigen::MatrixXd Vision_target_pose_mean(6);//用于存储识别位置平均值
    bool cmd_runsts = false; // 发出运动指令状态
    bool ok_enqueue = false; // 计算成功允许运动
    bool motion_started = false;
    Eigen::VectorXd tracked_joint_goal_hw;
    bool tracked_joint_goal_valid = false;
    double tracked_joint_goal_tol_rad = 0.03;
    int completion_inactive_consec = 0;
    int completion_settle_consec = 0;
    int tracked_motion_mode = -1;
    int last_mode = -1;
    int oldcase = 0;
    // int mode = 0;

    int mode = -1;
    // HMI: when user triggers a PLC case button, main thread will write D1510 and also run the same case locally.
    int hmi_force_case = -1;
    int chained_case_override = -1;

    // publish status at low rate to reduce overhead
    auto last_status_pub = std::chrono::steady_clock::now();
    auto last_mode_pending_log = std::chrono::steady_clock::now() - std::chrono::seconds(1);
    // Track one motion command from "accepted" to "really finished" so PLC/HMI completion is robust.
    auto begin_motion_tracking = [&](int mode_value, bool enqueue_ok, std::chrono::steady_clock::duration timeout,
                                     const Eigen::VectorXd *joint_goal_hw = nullptr,
                                     double joint_goal_tol_rad = 0.03) {
        ok_enqueue = enqueue_ok;
        cmd_runsts = enqueue_ok;
        completion_sent = false;
        motion_started = false;
        completion_inactive_consec = 0;
        completion_settle_consec = 0;
        tracked_joint_goal_valid =
            joint_goal_hw && joint_goal_hw->size() == 6 && joint_goal_hw->allFinite();
        if (tracked_joint_goal_valid)
            tracked_joint_goal_hw = *joint_goal_hw;
        else
            tracked_joint_goal_hw.resize(0);
        tracked_joint_goal_tol_rad = std::clamp(joint_goal_tol_rad, 0.005, 0.25);
        tracked_motion_mode = enqueue_ok ? mode_value : -1;
        cmdstart = std::chrono::steady_clock::now();

        auto_active.store(enqueue_ok, std::memory_order_relaxed);
        auto_dumped.store(false, std::memory_order_relaxed);
        deadline = std::chrono::steady_clock::now() + timeout;
        if (enqueue_ok && PlannerEvalEnabled())
        {
            const bool rtlog_on = g_rtlog_enable.load(std::memory_order_relaxed);
            if (!rtlog_on)
            {
                g_rtlog_n.store(0, std::memory_order_relaxed);
                g_rtlog_label = "plan_eval_mode_" + std::to_string(mode_value);
                g_rtlog_path = MakeTimestampedCsvName("rt_plan_eval_mode" + std::to_string(mode_value));
                g_rtlog_enable.store(true, std::memory_order_relaxed);
                std::cout << "[plan_eval] capture start: " << g_rtlog_path
                          << " label=" << g_rtlog_label << std::endl;
            }
        }

        if (!enqueue_ok)
        {
            g_rtlog_enable.store(false, std::memory_order_relaxed);
            DumpRtLogToCsv(g_rtlog_path);
            std::cout << "[main:log] enqueue failed -> dumped: " << g_rtlog_path << "\n";
            auto_active.store(false, std::memory_order_relaxed);
            auto_dumped.store(true, std::memory_order_relaxed);
        }
    };
    auto motion_completion_ready = [&](std::chrono::steady_clock::duration motion_elapsed) {
        const bool motion_active_now = arm.Is_Motion_Active();
        const bool pending_motion_now = arm.Has_Pending_Motion();
        if (motion_active_now)
            motion_started = true;

        if (motion_active_now || pending_motion_now)
        {
            completion_inactive_consec = 0;
            completion_settle_consec = 0;
            return false;
        }

        ++completion_inactive_consec;

        Eigen::VectorXd q_now = ec.Get_Joint_Angle();
        const bool q_now_valid = (q_now.size() == 6 && q_now.allFinite());

        bool goal_ok = !tracked_joint_goal_valid;
        if (tracked_joint_goal_valid)
        {
            if (q_now_valid)
            {
                const double goal_err_inf = (q_now - tracked_joint_goal_hw).cwiseAbs().maxCoeff();
                goal_ok = std::isfinite(goal_err_inf) && (goal_err_inf <= tracked_joint_goal_tol_rad);
            }
            else
            {
                goal_ok = false;
            }
        }

        Eigen::VectorXd dq_out_hw;
        double dq_inf = std::numeric_limits<double>::infinity();
        if (arm.TryGet_Last_Dq_Out_Hw(dq_out_hw) && dq_out_hw.size() == 6 && dq_out_hw.allFinite())
            dq_inf = dq_out_hw.cwiseAbs().maxCoeff();
        const bool velocity_ok = std::isfinite(dq_inf) && (dq_inf <= 0.05);

        Eigen::VectorXd q_send_hw;
        double track_err_inf = std::numeric_limits<double>::infinity();
        if (q_now_valid &&
            arm.TryGet_Last_Send_Hw(q_send_hw) && q_send_hw.size() == 6 && q_send_hw.allFinite())
            track_err_inf = (q_send_hw - q_now).cwiseAbs().maxCoeff();
        const bool track_ok = std::isfinite(track_err_inf) && (track_err_inf <= 0.08);

        const bool settle_sample_ok = velocity_ok && track_ok && goal_ok;
        if (settle_sample_ok)
            ++completion_settle_consec;
        else
            completion_settle_consec = 0;

        if (!motion_started && !tracked_joint_goal_valid &&
            motion_elapsed <= std::chrono::milliseconds(500))
            return false;

        const int required_inactive = tracked_joint_goal_valid ? 2 : 1;
        const int required_settle = tracked_joint_goal_valid ? 3 : 2;
        return completion_inactive_consec >= required_inactive &&
               completion_settle_consec >= required_settle;
    };

    // Keep timeout policy consistent across HMI / PLC paths.
    auto timeout_from_plan_total_s = [&](double plan_total_s, double min_s, double max_s) {
        if (!(plan_total_s > 0.0) || !std::isfinite(plan_total_s))
            plan_total_s = min_s;
        const double scaled = std::clamp(plan_total_s * 1.7 + 2.0, min_s, max_s);
        const long long ms = (long long)std::llround(1000.0 * scaled);
        return std::chrono::milliseconds(std::max<long long>(1000, ms));
    };

    auto estimate_timeout_from_joint_delta = [&](const Eigen::VectorXd& q_start_hw,
                                                 const Eigen::VectorXd& q_goal_hw) {
        if (q_start_hw.size() != 6 || q_goal_hw.size() != 6 ||
            !q_start_hw.allFinite() || !q_goal_hw.allFinite())
        {
            return std::chrono::milliseconds(30000);
        }
        std::array<double, 6> vmax_eff{};
        {
            std::lock_guard<std::mutex> lk(g_ui_st.m);
            const double scale = std::clamp((double)g_ui_st.speed_pct / 100.0,
                                            static_cast<double>(kSpeedPctHardMin) / 100.0, 1.0);
            for (int i = 0; i < 6; ++i)
                vmax_eff[i] = std::max(0.05, vmax_cmd[i] * scale * 0.65);
        }
        double t_need = 0.0;
        for (int i = 0; i < 6; ++i)
        {
            const double dq = std::abs(q_goal_hw[i] - q_start_hw[i]);
            t_need = std::max(t_need, dq / vmax_eff[i]);
        }
        return timeout_from_plan_total_s(t_need, 8.0, 120.0);
    };

    auto extract_hw_span_from_time_result = [&](const robot::TimeParameterizationResult& tr,
                                                const Eigen::VectorXd& q_start_hw,
                                                Eigen::VectorXd* q_goal_hw,
                                                Eigen::Array<double, 6, 1>* max_abs_delta_hw) {
        if (!q_goal_hw || !max_abs_delta_hw)
            return false;
        if (q_start_hw.size() != 6 || !q_start_hw.allFinite())
            return false;
        if (tr.trajectory.points.empty())
            return false;

        Eigen::VectorXd q_last_hw = q_start_hw;
        Eigen::Array<double, 6, 1> max_abs = Eigen::Array<double, 6, 1>::Zero();
        for (const auto& pt : tr.trajectory.points)
        {
            if (pt.q_model.v.size() != 6 || !pt.q_model.v.allFinite())
                return false;
            const Eigen::VectorXd q_hw = ctx.arm->ModelToHw(pt.q_model.v);
            if (q_hw.size() != 6 || !q_hw.allFinite())
                return false;
            for (int i = 0; i < 6; ++i)
                max_abs[i] = std::max(max_abs[i], std::abs(q_hw[i] - q_start_hw[i]));
            q_last_hw = q_hw;
        }
        *q_goal_hw = q_last_hw;
        *max_abs_delta_hw = max_abs;
        return true;
    };

    auto log_joint_space_consistency = [&](const Eigen::VectorXd& q_hw, const char* tag) {
        const char* label = (tag && tag[0] != '\0') ? tag : "unknown";
        if (q_hw.size() != 6 || !q_hw.allFinite())
        {
            std::cout << "[joint_space_check][" << label << "] invalid_q_hw\n";
            return;
        }
        try
        {
            const Eigen::VectorXd q_model = ctx.arm->HwToModel(q_hw);
            const Eigen::VectorXd q_hw_rt = ctx.arm->ModelToHw(q_model);
            const Eigen::VectorXd q_model_rt = ctx.arm->HwToModel(q_hw_rt);
            const double hw_rt_inf = (q_hw_rt - q_hw).cwiseAbs().maxCoeff();
            const double model_rt_inf = (q_model_rt - q_model).cwiseAbs().maxCoeff();
            std::cout << "[joint_space_check][" << label << "]"
                      << " hw_rt_inf=" << hw_rt_inf
                      << " model_rt_inf=" << model_rt_inf
                      << " q_hw=" << q_hw.transpose()
                      << " q_model=" << q_model.transpose() << "\n";
        }
        catch (const std::exception& e)
        {
            std::cout << "[joint_space_check][" << label << "] exception=" << e.what() << "\n";
        }
    };

    auto try_enqueue_movej_preplanned = [&](const Eigen::VectorXd& q_start_hw,
                                            const Eigen::VectorXd& q_goal_hw,
                                            const std::string& label_prefix,
                                            bool* used_segmented,
                                            double* planned_total_s,
                                            std::string* fail_reason) {
        if (used_segmented) *used_segmented = false;
        if (planned_total_s) *planned_total_s = 0.0;
        if (fail_reason) fail_reason->clear();

        if (q_start_hw.size() != 6 || q_goal_hw.size() != 6 ||
            !q_start_hw.allFinite() || !q_goal_hw.allFinite())
        {
            if (fail_reason) *fail_reason = "invalid_movej_start_or_goal";
            return false;
        }

        RobotArm::PlanReport rep_single;
        robot::TimeParameterizationResult tr_single;
        const bool preplan_ok =
            ctx.arm->SelfTest_MoveJ(q_start_hw, q_goal_hw, nullptr, &rep_single, &tr_single);
        PrintPlanReport(label_prefix + "_MoveJ", rep_single);
        if (preplan_ok && tr_single.ok &&
            ctx.arm->Enqueue_Preplanned_TimeResult(tr_single, label_prefix + "_MoveJ"))
        {
            if (planned_total_s) *planned_total_s = tr_single.report.total_time_s;
            return true;
        }
        if (fail_reason && !rep_single.reason.empty())
            *fail_reason = rep_single.reason;

        const Eigen::Array<double, 6, 1> abs_delta = (q_goal_hw - q_start_hw).cwiseAbs().array();
        const double max_abs_delta = abs_delta.maxCoeff();
        int segments = 1;
        if (max_abs_delta > 0.45)
            segments = std::clamp((int)std::ceil(max_abs_delta / 0.35), 2, 8);

        if (segments > 1)
        {
            Eigen::MatrixXd q_seq(6, segments + 1);
            for (int i = 0; i <= segments; ++i)
            {
                const double alpha = (double)i / (double)segments;
                q_seq.col(i) = q_start_hw + alpha * (q_goal_hw - q_start_hw);
            }

            RobotArm::PlanReport rep_seq;
            robot::TimeParameterizationResult tr_seq;
            const bool seq_ok = ctx.arm->SelfTest_MoveJSequence(q_seq, nullptr, &rep_seq, &tr_seq);
            PrintPlanReport(label_prefix + "_MoveJSeq", rep_seq);
            if (seq_ok && tr_seq.ok &&
                ctx.arm->Enqueue_Preplanned_TimeResult(tr_seq, label_prefix + "_MoveJSeq"))
            {
                if (used_segmented) *used_segmented = true;
                if (planned_total_s) *planned_total_s = tr_seq.report.total_time_s;
                return true;
            }
            if (fail_reason && fail_reason->empty() && !rep_seq.reason.empty())
                *fail_reason = rep_seq.reason;
        }
        return false;
    };

    auto try_enqueue_movel_preplanned_common = [&](const Eigen::VectorXd& q_start_hw,
                                                   const Eigen::VectorXd& pose_start,
                                                   const Eigen::VectorXd& pose_target,
                                                   const char* label,
                                                   bool industrial_fast,
                                                   Eigen::VectorXd* q_goal_hw_out,
                                                   double* planned_total_s_out,
                                                   std::string* fail_reason_out) -> bool {
        if (planned_total_s_out) *planned_total_s_out = 0.0;
        if (fail_reason_out) fail_reason_out->clear();
        if (q_goal_hw_out) *q_goal_hw_out = q_start_hw;

        if (q_start_hw.size() != 6 || pose_start.size() != 6 || pose_target.size() != 6 ||
            !q_start_hw.allFinite() || !pose_start.allFinite() || !pose_target.allFinite())
        {
            if (fail_reason_out) *fail_reason_out = "invalid_movel_input";
            return false;
        }

        const double move_dist_m = (pose_target.head<3>() - pose_start.head<3>()).norm();

        RobotArm::PlanReport rep;
        robot::TimeParameterizationResult tr;
        const bool plan_ok = industrial_fast
                                 ? ctx.arm->SelfTest_MoveL_IndustrialFast(q_start_hw, pose_target, nullptr, &rep, &tr)
                                 : ctx.arm->SelfTest_MoveL(q_start_hw, q_start_hw, pose_target, nullptr, &rep, &tr);
        PrintPlanReport(industrial_fast ? std::string(label) + "_fast" : std::string(label), rep);
        if (!plan_ok || !tr.ok)
        {
            if (fail_reason_out)
                *fail_reason_out = rep.reason.empty() ? "selftest_failed" : rep.reason;
            return false;
        }

        const double hard_max_plan_s = std::clamp(
            getenv_double_main("ROBOT_MAIN_MOVEL_HARD_MAX_PLAN_S", 120.0), 5.0, 600.0);
        if (tr.report.total_time_s > hard_max_plan_s)
        {
            if (fail_reason_out)
            {
                std::ostringstream oss;
                oss << "plan_total_too_long=" << tr.report.total_time_s
                    << "s hard_max_s=" << hard_max_plan_s;
                *fail_reason_out = oss.str();
            }
            return false;
        }
        const bool enforce_local_throughput_gate =
            getenv_bool_main("ROBOT_MAIN_MOVEL_LOCAL_THROUGHPUT_GATE_ENABLE", false);
        if (enforce_local_throughput_gate && move_dist_m > 1e-3)
        {
            int speed_pct_state = 20;
            {
                std::lock_guard<std::mutex> lk(g_ui_st.m);
                if (g_ui_st.speed_pct >= 10 && g_ui_st.speed_pct <= 100)
                    speed_pct_state = g_ui_st.speed_pct;
            }
            const double speed_scale_state =
                std::clamp(static_cast<double>(speed_pct_state) / 100.0,
                           static_cast<double>(kSpeedPctHardMin) / 100.0, 1.00);
            const double tcp_cap_m_s = std::max(1e-4, hmi_tcp_vmax * speed_scale_state * 0.98);
            const double nominal_s = move_dist_m / tcp_cap_m_s;
            const double max_time_factor = std::clamp(
                getenv_double_main("ROBOT_MAIN_MOVEL_MAX_TIME_FACTOR", 2.8), 1.2, 20.0);
            const double allowed_s = std::max(0.25, nominal_s * max_time_factor + 0.4);
            if (std::isfinite(tr.report.total_time_s) && tr.report.total_time_s > allowed_s)
            {
                if (fail_reason_out)
                {
                    std::ostringstream oss;
                    oss << "plan_total_too_slow total_s=" << tr.report.total_time_s
                        << " allowed_s=" << allowed_s
                        << " move_m=" << move_dist_m
                        << " tcp_cap_m_s=" << tcp_cap_m_s;
                    *fail_reason_out = oss.str();
                }
                return false;
            }
        }

        Eigen::VectorXd q_goal_try_hw;
        Eigen::Array<double, 6, 1> max_abs_delta_hw;
        if (!extract_hw_span_from_time_result(tr, q_start_hw, &q_goal_try_hw, &max_abs_delta_hw))
        {
            if (fail_reason_out) *fail_reason_out = "extract_hw_span_failed";
            return false;
        }

        if (!ctx.arm->Enqueue_Preplanned_TimeResult(tr, label))
        {
            if (fail_reason_out) *fail_reason_out = "enqueue_preplanned_failed";
            return false;
        }

        if (q_goal_hw_out) *q_goal_hw_out = q_goal_try_hw;
        if (planned_total_s_out) *planned_total_s_out = tr.report.total_time_s;
        return true;
    };

    HandEyeCalibrationState handeye_calib;
    for (int i = 0; i < 6; ++i)
        handeye_calib.tool_to_camera_pose_xyzrpy[i] = vision_default_tool_to_camera_pose[i];
    auto handeye_last_preview = std::chrono::steady_clock::now() - std::chrono::seconds(1);
    auto publish_hmi_notice = [&](const std::string& msg) {
        std::lock_guard<std::mutex> lk(g_ui_st.m);
        g_ui_st.hmi_notice = msg;
        g_ui_st.hmi_notice_seq += 1;
    };
    auto reset_handeye_calibration = [&]() {
        g_handeye_active.store(false, std::memory_order_relaxed);
        if (handeye_calib.speed_override_active)
        {
            g_ui_cmd.speed_pct_req.store(std::clamp(handeye_calib.speed_pct_before, kSpeedPctHardMin, 100),
                                         std::memory_order_relaxed);
        }
        if (handeye_calib.camera)
        {
            try { handeye_calib.camera->StopStream(); } catch (...) {}
        }
        handeye_calib = HandEyeCalibrationState{};
        for (int i = 0; i < 6; ++i)
            handeye_calib.tool_to_camera_pose_xyzrpy[i] = vision_default_tool_to_camera_pose[i];
        handeye_last_preview = std::chrono::steady_clock::now() - std::chrono::seconds(1);
        std::lock_guard<std::mutex> lk(g_ui_st.m);
        g_ui_st.camera_connected = false;
        g_ui_st.camera_pose.fill(0.0);
    };
    auto is_duplicate_accepted_pose = [&](const Eigen::VectorXd& q_hw,
                                          const Eigen::VectorXd& tool_pose,
                                          std::string* reason_out) -> bool {
        if (reason_out)
            reason_out->clear();
        if (q_hw.size() != 6 || !q_hw.allFinite() || tool_pose.size() != 6 || !tool_pose.allFinite())
            return false;

        const double q_tol_rad = std::clamp(
            getenv_double_main("HAND_EYE_DUP_Q_INF_RAD", 0.003), 0.0002, 0.05);
        const double pos_tol_m = std::clamp(
            getenv_double_main("HAND_EYE_DUP_POS_M", 0.003), 0.0002, 0.05);
        const double rot_tol_rad = std::clamp(
            getenv_double_main("HAND_EYE_DUP_ROT_RAD", 0.03), 0.001, 0.50);
        constexpr double kTwoPi = 2.0 * 3.14159265358979323846;

        for (const auto& s : handeye_calib.samples)
        {
            if (!s.accepted)
                continue;
            if (s.q_hw.size() != 6 || !s.q_hw.allFinite() || s.tool_pose.size() != 6 || !s.tool_pose.allFinite())
                continue;

            const double dq_inf = (q_hw - s.q_hw).cwiseAbs().maxCoeff();
            const double dpos = (tool_pose.head<3>() - s.tool_pose.head<3>()).norm();
            Eigen::Vector3d drot_wrap{0.0, 0.0, 0.0};
            for (int i = 0; i < 3; ++i)
            {
                drot_wrap[i] = std::remainder(tool_pose[3 + i] - s.tool_pose[3 + i], kTwoPi);
            }
            const double drot = drot_wrap.norm();
            if (dq_inf <= q_tol_rad && dpos <= pos_tol_m && drot <= rot_tol_rad)
            {
                if (reason_out)
                {
                    std::ostringstream oss;
                    oss << "duplicate accepted pose: dq_inf=" << dq_inf
                        << " dpos=" << dpos << " drot=" << drot;
                    *reason_out = oss.str();
                }
                return true;
            }
        }
        return false;
    };
    auto capture_handeye_sample = [&](int sample_idx,
                                      const Eigen::VectorXd& q_meas,
                                      const Eigen::VectorXd& tool_pose_now,
                                      const Eigen::VectorXd& target_pose_now,
                                      std::string* quality_reason_out) -> bool {
        if (quality_reason_out)
            quality_reason_out->clear();
        if (!handeye_calib.camera)
        {
            handeye_calib.fail_reason = "camera is not initialized";
            if (quality_reason_out)
                *quality_reason_out = handeye_calib.fail_reason;
            return false;
        }

        cv::Mat rgb_image, depth_image;
        const int capture_flush_frames = std::clamp(
            EnvIntOrDefault("HAND_EYE_CAPTURE_FLUSH_FRAMES", 2), 0, 8);
        const int capture_flush_interval_ms = std::clamp(
            EnvIntOrDefault("HAND_EYE_CAPTURE_FLUSH_INTERVAL_MS", 35), 0, 200);
        for (int i = 0; i < capture_flush_frames; ++i)
        {
            cv::Mat rgb_flush;
            cv::Mat depth_flush;
            handeye_calib.camera->Get_Image(rgb_flush, depth_flush);
            if (capture_flush_interval_ms > 0)
                std::this_thread::sleep_for(std::chrono::milliseconds(capture_flush_interval_ms));
        }
        for (int retry = 0; retry < 6; ++retry)
        {
            handeye_calib.camera->Get_Image(rgb_image, depth_image);
            if (!rgb_image.empty() && !depth_image.empty())
                break;
            std::this_thread::sleep_for(std::chrono::milliseconds(120));
        }
        PublishHmiCameraFrame(rgb_image);
        {
            std::lock_guard<std::mutex> lk(g_ui_st.m);
            g_ui_st.camera_connected = !rgb_image.empty();
        }

        HandEyeSampleRecord rec;
        rec.sample_idx = sample_idx;
        rec.capture_unix_ms = static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::milliseconds>(
                std::chrono::system_clock::now().time_since_epoch()).count());
        rec.q_hw = q_meas;
        rec.q_model = Eigen::VectorXd::Zero(6);
        if (q_meas.size() == 6 && q_meas.allFinite())
        {
            try
            {
                const Eigen::VectorXd q_model_now = arm.HwToModel(q_meas);
                if (q_model_now.size() == 6 && q_model_now.allFinite())
                    rec.q_model = q_model_now;
            }
            catch (const std::exception& e)
            {
                std::cerr << "[main:case 400] HwToModel failed during capture: " << e.what() << "\n";
            }
        }
        rec.tool_pose = tool_pose_now;
        rec.target_pose = target_pose_now;

        std::ostringstream stem_ss;
        stem_ss << "sample_" << std::setw(3) << std::setfill('0') << sample_idx;
        const std::string stem = stem_ss.str();
        const std::filesystem::path raw_path = handeye_calib.out_dir / "rgb" / ("rgb_" + stem + ".png");
        const std::filesystem::path depth_raw_path = handeye_calib.out_dir / "depth" / ("depth_" + stem + ".png");
        const std::filesystem::path pose_path = handeye_calib.out_dir / "pose" / ("pose_" + stem + ".csv");
        rec.image_path = (std::filesystem::path("rgb") / ("rgb_" + stem + ".png")).string();
        rec.depth_path = (std::filesystem::path("depth") / ("depth_" + stem + ".png")).string();
        rec.pose_path = (std::filesystem::path("pose") / ("pose_" + stem + ".csv")).string();
        rec.annotated_path.clear();

        if (rgb_image.empty() || depth_image.empty())
        {
            rec.reject_reason = rgb_image.empty() ? "empty_image" : "empty_depth";
            rec.accepted = false;
            handeye_calib.samples.push_back(rec);
            WriteHandEyeSamplesCsv(handeye_calib);
            if (quality_reason_out)
                *quality_reason_out = rec.reject_reason;
            return false;
        }

        bool capture_sync_ok = true;
        std::string capture_sync_reason;
        Eigen::VectorXd q_after_capture = ec.Get_Joint_Angle();
        if (q_after_capture.size() != 6 || !q_after_capture.allFinite())
        {
            capture_sync_ok = false;
            capture_sync_reason = "invalid q feedback after image capture";
        }
        else
        {
            const double capture_sync_q_inf_tol_rad = std::clamp(
                getenv_double_main("HAND_EYE_CAPTURE_SYNC_Q_INF_RAD", 0.003), 0.0001, 0.05);
            const double dq_inf = (q_after_capture - q_meas).cwiseAbs().maxCoeff();
            if (!(std::isfinite(dq_inf) && dq_inf <= capture_sync_q_inf_tol_rad))
            {
                std::ostringstream oss;
                oss << "capture pose drift: dq_inf=" << dq_inf
                    << " > " << capture_sync_q_inf_tol_rad;
                capture_sync_reason = oss.str();
                capture_sync_ok = false;
            }
            else
            {
                Eigen::VectorXd pose_after_capture;
                if (!try_compute_tool_pose(q_after_capture, &pose_after_capture, "case400_capture_pose_after"))
                {
                    capture_sync_ok = false;
                    capture_sync_reason = "fk failed after image capture";
                }
                else if (pose_after_capture.size() != 6 || !pose_after_capture.allFinite())
                {
                    capture_sync_ok = false;
                    capture_sync_reason = "invalid tool pose after image capture";
                }
                else
                {
                    const double capture_sync_pos_tol_m = std::clamp(
                        getenv_double_main("HAND_EYE_CAPTURE_SYNC_POS_M", 0.0015), 0.0001, 0.05);
                    const double capture_sync_rot_tol_rad = std::clamp(
                        getenv_double_main("HAND_EYE_CAPTURE_SYNC_ROT_RAD", 0.02), 0.0005, 0.50);
                    const double dpos_m =
                        (pose_after_capture.head<3>() - tool_pose_now.head<3>()).norm();
                    const Eigen::Matrix4d T_before_capture = PoseVecToMatrix(tool_pose_now);
                    const Eigen::Matrix4d T_after_capture = PoseVecToMatrix(pose_after_capture);
                    const Eigen::Matrix3d R_rel =
                        T_before_capture.block<3, 3>(0, 0).transpose() *
                        T_after_capture.block<3, 3>(0, 0);
                    const double cos_theta = std::clamp((R_rel.trace() - 1.0) * 0.5, -1.0, 1.0);
                    const double drot_rad = std::acos(cos_theta);
                    if (!(std::isfinite(dpos_m) && std::isfinite(drot_rad) &&
                          dpos_m <= capture_sync_pos_tol_m &&
                          drot_rad <= capture_sync_rot_tol_rad))
                    {
                        std::ostringstream oss;
                        oss << "capture pose drift: dpos_m=" << dpos_m
                            << " drot_rad=" << drot_rad
                            << " > (" << capture_sync_pos_tol_m
                            << ", " << capture_sync_rot_tol_rad << ")";
                        capture_sync_reason = oss.str();
                        capture_sync_ok = false;
                    }
                }
            }
        }

        const HandEyeCaptureInputColorOrder capture_color_order = GetHandEyeCaptureInputColorOrder();
        const bool input_is_bgr = (capture_color_order == HandEyeCaptureInputColorOrder::BGR);
        cv::Mat raw_to_save = rgb_image;
        if (rgb_image.channels() == 3 && !input_is_bgr)
        {
            // OpenCV encoders expect BGR layout for natural colors on disk.
            cv::cvtColor(rgb_image, raw_to_save, cv::COLOR_RGB2BGR);
        }
        const bool image_ok = cv::imwrite(raw_path.string(), raw_to_save);
        const bool depth_ok = (depth_image.type() == CV_16UC1) &&
                              cv::imwrite(depth_raw_path.string(), depth_image);
        const bool pose_ok = WriteHandEyePoseSnapshot(pose_path, q_meas, tool_pose_now);
        HandEyeDetection det;
        if (pose_ok && capture_sync_ok &&
            handeye_calib.dictionary && handeye_calib.board)
        {
            const auto intr = handeye_calib.camera->GetOutputIntrinsics();
            det = DetectHandEyeBoard(rgb_image, intr, handeye_calib.dictionary, handeye_calib.board);
        }
        rec.marker_count = det.marker_count;
        rec.charuco_count = det.charuco_count;
        rec.reproj_rmse = det.reproj_rmse;
        rec.sharpness_lap_var = ComputeImageLaplacianVariance(rgb_image);
        rec.rvec_target_to_cam = det.rvec;
        rec.tvec_target_to_cam = det.tvec;
        std::string quality_reason;
        bool quality_ok = false;
        if (capture_sync_ok)
        {
            quality_ok = CheckHandEyeDetectionQuality(det, rec.sharpness_lap_var, &quality_reason);
        }
        else
        {
            quality_ok = false;
            quality_reason = capture_sync_reason;
        }
        if (!image_ok)
        {
            rec.reject_reason = "save_rgb_failed";
        }
        else if (!depth_ok)
        {
            rec.reject_reason = (depth_image.type() == CV_16UC1) ? "save_depth_failed" : "depth_type_not_u16";
        }
        else if (!pose_ok)
        {
            rec.reject_reason = "save_pose_failed";
        }
        else
        {
            rec.reject_reason = quality_ok ? std::string{} : quality_reason;
        }

        cv::Mat annotated = det.annotated.empty() ? rgb_image.clone() : det.annotated.clone();
        {
            std::ostringstream overlay;
            overlay << "sample=" << sample_idx
                    << " mark=" << rec.marker_count
                    << " charuco=" << rec.charuco_count
                    << " rmse=" << (std::isfinite(rec.reproj_rmse) ? rec.reproj_rmse : -1.0)
                    << " sharp=" << (std::isfinite(rec.sharpness_lap_var) ? rec.sharpness_lap_var : -1.0);
            cv::putText(annotated, overlay.str(), cv::Point(20, 35), cv::FONT_HERSHEY_SIMPLEX, 0.65,
                        cv::Scalar(50, 255, 50), 2, cv::LINE_AA);
            if (!quality_ok)
            {
                cv::putText(annotated, "reject: " + quality_reason, cv::Point(20, 70), cv::FONT_HERSHEY_SIMPLEX, 0.62,
                            cv::Scalar(40, 40, 255), 2, cv::LINE_AA);
            }
        }
        const std::filesystem::path annotated_path =
            handeye_calib.out_dir / "rgb" / ("annotated_" + stem + ".png");
        cv::Mat annotated_to_save = annotated;
        if (annotated.channels() == 3 && !input_is_bgr)
        {
            cv::cvtColor(annotated, annotated_to_save, cv::COLOR_RGB2BGR);
        }
        if (cv::imwrite(annotated_path.string(), annotated_to_save))
        {
            rec.annotated_path = (std::filesystem::path("rgb") / ("annotated_" + stem + ".png")).string();
        }

        bool duplicate_pose = false;
        std::string duplicate_reason;
        if (image_ok && depth_ok && pose_ok && capture_sync_ok && quality_ok)
        {
            duplicate_pose = is_duplicate_accepted_pose(q_meas, tool_pose_now, &duplicate_reason);
            if (duplicate_pose)
                rec.reject_reason = duplicate_reason.empty() ? "duplicate accepted pose" : duplicate_reason;
        }

        rec.accepted = image_ok && depth_ok && pose_ok && capture_sync_ok && quality_ok && !duplicate_pose;
        if (rec.accepted)
            handeye_calib.accepted_samples += 1;
        handeye_calib.samples.push_back(rec);
        WriteHandEyeSamplesCsv(handeye_calib);
        WriteHandEyeQualityAcceptedCsv(handeye_calib);
        std::cout << "[main:case 400] sample=" << sample_idx
                  << " accepted=" << (rec.accepted ? 1 : 0)
                  << " marker=" << rec.marker_count
                  << " charuco=" << rec.charuco_count
                  << " rmse=" << rec.reproj_rmse
                  << " sharp=" << rec.sharpness_lap_var
                  << (rec.reject_reason.empty() ? "" : (" reject=" + rec.reject_reason))
                  << " color_in=" << HandEyeCaptureInputColorOrderName(capture_color_order)
                  << " q_hw=" << q_meas.transpose()
                  << " tcp_pose=" << tool_pose_now.transpose()
                  << " image=" << raw_path
                  << " depth=" << depth_raw_path
                  << " pose=" << pose_path << "\n";
        if (!rec.accepted && quality_reason_out)
            *quality_reason_out = rec.reject_reason.empty() ? "quality_rejected" : rec.reject_reason;
        return rec.accepted;
    };
    auto build_jog_trace_tag = [](const Eigen::VectorXd& vec,
                                  const std::array<const char*, 6>& axis_names,
                                  const std::string& prefix) {
        int dom_axis = 0;
        double dom_abs = 0.0;
        if (vec.size() == 6)
        {
            dom_abs = std::abs(vec[0]);
            for (int i = 1; i < 6; ++i)
            {
                const double a = std::abs(vec[i]);
                if (a > dom_abs)
                {
                    dom_abs = a;
                    dom_axis = i;
                }
            }
        }
        const char* axis = axis_names[std::clamp(dom_axis, 0, 5)];
        const char sign = ((vec.size() == 6 && vec[dom_axis] < 0.0) ? 'n' : 'p');
        std::ostringstream oss;
        oss << prefix << "_" << axis << sign;
        return oss.str();
    };
    int hmi_speed_pct_cached = 20;
    bool ec_jog_profile_active = false;
    auto apply_ec_command_profile = [&](bool jog_profile_active_now, bool force_apply) {
        if (!force_apply && ec_jog_profile_active == jog_profile_active_now)
            return;
        const int db_counts = jog_profile_active_now ? rt_jog_target_deadband : rt_target_deadband;
        const bool shaper_enable = jog_profile_active_now ? rt_jog_enable_command_shaper : rt_enable_command_shaper;
        const double scale = std::clamp(static_cast<double>(hmi_speed_pct_cached) / 100.0,
                                        static_cast<double>(kSpeedPctHardMin) / 100.0, 1.00);
        ec.Set_Target_Deadband_Counts(db_counts);
        ec.Enable_Command_Shaper(shaper_enable);
        // Keep limits coherent with current HMI speed. (When shaper is off during jog, these limits are inert.)
        ec.Set_Joint_Command_Limits(rt_shaper_vmax * scale, rt_shaper_amax * scale, rt_shaper_jmax * scale);
        if (ec_jog_profile_active != jog_profile_active_now)
        {
            std::cout << "[hmi:jog_profile] mode="
                      << (jog_profile_active_now ? "jog_streaming" : "planner_default")
                      << " deadband_counts=" << db_counts
                      << " shaper=" << (shaper_enable ? 1 : 0) << std::endl;
            ec_jog_profile_active = jog_profile_active_now;
        }
    };
    auto apply_hmi_speed_pct = [&](int pct) {
        const bool handeye_slow_profile = g_handeye_active.load(std::memory_order_relaxed);
        const int min_pct = handeye_slow_profile ? kSpeedPctHardMin : kSpeedPctUiMin;
        const int clamped_pct = std::clamp(pct, min_pct, 100);
        const double scale = static_cast<double>(clamped_pct) / 100.0;
        const double acc_floor = handeye_slow_profile ? kHandEyeAccScaleFloor : kNormalAccScaleFloor;
        const double jerk_floor = handeye_slow_profile ? kHandEyeJerkScaleFloor : kNormalJerkScaleFloor;
        const double acc_scale = std::max(acc_floor, std::pow(scale, 0.70));
        const double jerk_scale = std::max(jerk_floor, std::pow(scale, 0.55));
        hmi_speed_pct_cached = clamped_pct;
        arm.Set_Joint_Speed_Limit(vmax_cmd * scale);
        arm.Set_Joint_Accel_Limit(amax_cmd * acc_scale);
        arm.Set_Joint_Jerk_Limit(jmax_cmd * jerk_scale);
        arm.Set_Cartesian_TCP_Speed_Limits(hmi_tcp_vmax * scale, hmi_tcp_wmax * scale);
        arm.Set_Cartesian_TCP_Limits(hmi_tcp_vmax * scale,
                                     hmi_tcp_amax * acc_scale,
                                     hmi_tcp_jmax * jerk_scale);
        ec.Set_Joint_Command_Limits(rt_shaper_vmax * scale, rt_shaper_amax * scale, rt_shaper_jmax * scale);
        for (int i = 0; i < 6; ++i)
        {
            double jog_v_scale = 0.35;
            if (i == 0)
                jog_v_scale = 0.50;
            else if (i == 1)
                jog_v_scale = 0.40;
            const double vmax_floor = (i == 1) ? 0.008 : 0.02;
            double vmax_jog = std::max(vmax_floor, vmax_cmd[i] * scale * jog_v_scale);
            double amax_floor = 0.05;
            if (i == 0)
                amax_floor = 0.20;
            else if (i == 1)
                amax_floor = 0.12;
            double a_scale = 0.35;
            if (i == 1)
                a_scale = 0.45;
            double amax_jog = std::max(amax_floor, amax_cmd[i] * 0.5 * scale * a_scale);
            if (i == 1)
            {
                // J2 needs enough command authority to avoid low-speed stiction stop-go behavior.
                const double j2_v_cap = std::max(0.015, 0.30 * scale);
                const double j2_a_cap = std::max(0.05, 0.75 * scale);
                vmax_jog = std::min(vmax_jog, j2_v_cap);
                amax_jog = std::min(amax_jog, j2_a_cap);
            }
            g_rt_jog_limits.joint_vmax_hw[i].store(vmax_jog, std::memory_order_relaxed);
            g_rt_jog_limits.joint_amax_hw[i].store(amax_jog, std::memory_order_relaxed);
        }
        // Keep jog/cartesian display and planner TCP limit in the same units.
        g_rt_jog_limits.cart_lin_max_m_s.store(std::max(0.003, hmi_tcp_vmax * scale),
                                               std::memory_order_relaxed);
        g_rt_jog_limits.cart_ang_max_rad_s.store(std::max(0.02, hmi_tcp_wmax * scale * 0.15),
                                                 std::memory_order_relaxed);
        std::ostringstream oss;
        oss << "[hmi:speed] pct=" << clamped_pct
            << " scale=" << scale
            << " profile=" << (handeye_slow_profile ? "handeye_slow" : "default")
            << " acc_scale=" << acc_scale
            << " jerk_scale=" << jerk_scale
            << " jog_hw_vmax=";
        for (int i = 0; i < 6; ++i)
        {
            if (i > 0)
                oss << ",";
            oss << g_rt_jog_limits.joint_vmax_hw[i].load(std::memory_order_relaxed);
        }
        oss << " jog_hw_amax=";
        for (int i = 0; i < 6; ++i)
        {
            if (i > 0)
                oss << ",";
            oss << g_rt_jog_limits.joint_amax_hw[i].load(std::memory_order_relaxed);
        }
        oss << " cart_lin_max=" << g_rt_jog_limits.cart_lin_max_m_s.load(std::memory_order_relaxed)
            << " cart_ang_max=" << g_rt_jog_limits.cart_ang_max_rad_s.load(std::memory_order_relaxed);
        std::cout << oss.str() << std::endl;
        apply_ec_command_profile(ec_jog_profile_active, true);
        std::lock_guard<std::mutex> lk(g_ui_st.m);
        g_ui_st.speed_pct = clamped_pct;
    };
    auto stop_rt_jog = [&](bool hard_sync) {
        const RtJogMode prev_mode =
            (RtJogMode)g_rt_jog_cmd.mode.load(std::memory_order_relaxed);
        const bool had_active_jog_stream = (prev_mode != RtJogMode::None);
        const bool release_tail_running =
            g_rt_jog_release_active.load(std::memory_order_relaxed);
        const bool soft_release_needed =
            (!hard_sync) && (had_active_jog_stream || release_tail_running);
        if (hard_sync)
            apply_ec_command_profile(false, false);
        g_rt_jog_cmd.mode.store((int)RtJogMode::None, std::memory_order_relaxed);
        g_rt_jog_sid_active.store(0, std::memory_order_relaxed);
        g_rt_jog_cmd.last_update_ms.store(SteadyNowMs(), std::memory_order_relaxed);
        for (int i = 0; i < 6; ++i)
        {
            g_rt_jog_cmd.joint_vel_model[i].store(0.0, std::memory_order_relaxed);
            g_rt_jog_cmd.cart_twist_base[i].store(0.0, std::memory_order_relaxed);
        }
        // Soft release only freezes the RT command stream once; avoid planner flush+resync,
        // which can introduce a visible reverse pulse when feedback is slightly delayed.
        g_rt_jog_soft_hold_req.store(soft_release_needed ? 1 : 0, std::memory_order_relaxed);
        g_rt_jog_soft_flush_req.store(hard_sync ? 1 : 0, std::memory_order_relaxed);
        g_rt_jog_hard_stop_req.store(hard_sync ? 1 : 0, std::memory_order_relaxed);
        g_rt_jog_release_active.store(soft_release_needed, std::memory_order_relaxed);
        if (hard_sync)
        {
            // Hard stop for mode switches / e-stop path: clear queued motion and realign.
            const Eigen::VectorXd q_meas = ec.Get_Joint_Angle();
            ctx.arm->Request_Stop_RT();
            ctx.arm->Stop_Motion();
            if (q_meas.size() == 6 && q_meas.allFinite())
                ctx.arm->SyncToFeedbackIdle(q_meas, true);
        }
        const bool jog_log_active =
            g_rtlog_enable.load(std::memory_order_relaxed) &&
            (g_rtlog_label.rfind("hmi_jog_joint", 0) == 0 ||
             g_rtlog_label.rfind("hmi_jog_cart", 0) == 0);
        if (jog_log_active)
        {
            if (hard_sync)
            {
                const size_t rows = g_rtlog_n.load(std::memory_order_relaxed);
                g_rtlog_enable.store(false, std::memory_order_relaxed);
                if (rows > 0)
                {
                    DumpRtLogToCsv(g_rtlog_path);
                    std::cout << "[hmi:jog] dump: " << g_rtlog_path << std::endl;
                }
                g_rt_jog_dump_pending.store(0, std::memory_order_relaxed);
            }
            else
            {
                // Keep logging through soft-stop release tail; main loop will dump on settled state.
                g_rt_jog_dump_pending.store(1, std::memory_order_relaxed);
            }
        }
        g_rt_jog_sigma.store(std::numeric_limits<double>::infinity(), std::memory_order_relaxed);
    };
    auto start_rt_joint_jog = [&](const Eigen::VectorXd& vel_input,
                                  JointCmdSpace vel_space) {
        if (vel_input.size() != 6 || !vel_input.allFinite())
            return false;
        apply_ec_command_profile(true, false);
        Eigen::VectorXd vel_model = vel_input;
        if (vel_space == JointCmdSpace::Hw)
            vel_model = vel_input; // velocity is invariant under constant joint offset.
        const double vmax_abs = vel_model.cwiseAbs().maxCoeff();
        if (!std::isfinite(vmax_abs) || vmax_abs <= 1e-6)
        {
            stop_rt_jog(false);
            return true;
        }
        const RtJogMode prev_mode = (RtJogMode)g_rt_jog_cmd.mode.load(std::memory_order_relaxed);
        // Avoid per-axis/per-direction forced flush while staying in joint jog mode:
        // it creates visible discontinuity during operator's quick axis switching.
        const bool force_flush = false;
        const bool planner_busy = ctx.arm->Is_Motion_Active() || ctx.arm->Has_Pending_Motion();
        const bool need_mode_switch_flush =
            (prev_mode != RtJogMode::None && prev_mode != RtJogMode::Joint);
        const bool release_tail_pending =
            g_rt_jog_release_active.load(std::memory_order_relaxed) ||
            (g_rt_jog_soft_hold_req.load(std::memory_order_relaxed) == 1);
        const bool need_flush_sync =
            force_flush || need_mode_switch_flush || release_tail_pending ||
            (prev_mode == RtJogMode::None && planner_busy);
        const bool start_new_capture = (prev_mode != RtJogMode::Joint) || force_flush;
        if (start_new_capture)
        {
            g_rt_jog_dump_pending.store(0, std::memory_order_relaxed);
            if (need_flush_sync)
            {
                // New jog start must cancel stale soft-release tail from previous session.
                g_rt_jog_soft_hold_req.store(0, std::memory_order_relaxed);
                g_rt_jog_release_active.store(false, std::memory_order_relaxed);
                g_rt_jog_soft_flush_req.store(1, std::memory_order_relaxed);
                const Eigen::VectorXd q_meas = ec.Get_Joint_Angle();
                if (q_meas.size() == 6 && q_meas.allFinite())
                {
                    if (ctx.arm->Is_Motion_Active() || ctx.arm->Has_Pending_Motion())
                        ctx.arm->Stop_Motion();
                    ctx.arm->SyncToFeedbackIdle(q_meas, false);
                }
            }
            const bool had_prev_jog_log =
                g_rtlog_enable.load(std::memory_order_relaxed) &&
                (g_rtlog_label.rfind("hmi_jog_joint", 0) == 0 ||
                 g_rtlog_label.rfind("hmi_jog_cart", 0) == 0) &&
                (g_rtlog_n.load(std::memory_order_relaxed) > 0);
            if (had_prev_jog_log)
            {
                g_rtlog_enable.store(false, std::memory_order_relaxed);
                DumpRtLogToCsv(g_rtlog_path);
                std::cout << "[hmi:jog] rollover dump: " << g_rtlog_path << std::endl;
            }
            g_rtlog_n.store(0, std::memory_order_relaxed);
            const std::array<const char*, 6> joint_axis_names{{"J1", "J2", "J3", "J4", "J5", "J6"}};
            const std::string jog_tag = build_jog_trace_tag(vel_model, joint_axis_names, "hmi_jog_joint");
            g_rtlog_label = jog_tag;
            g_rtlog_path = MakeTimestampedCsvName("rt_" + jog_tag);
            g_rtlog_enable.store(true, std::memory_order_relaxed);
            std::cout << "[rtlog] capture start: " << g_rtlog_path
                      << " label=" << g_rtlog_label << std::endl;
        }
        for (int i = 0; i < 6; ++i)
            g_rt_jog_cmd.joint_vel_model[i].store(vel_model[i], std::memory_order_relaxed);
        g_rt_jog_cmd.last_update_ms.store(SteadyNowMs(), std::memory_order_relaxed);
        g_rt_jog_cmd.mode.store((int)RtJogMode::Joint, std::memory_order_relaxed);
        {
            static std::array<double, 6> s_last_logged_vel{{0.0, 0.0, 0.0, 0.0, 0.0, 0.0}};
            static bool s_last_logged_valid = false;
            bool changed = !s_last_logged_valid;
            for (int i = 0; i < 6; ++i)
            {
                if (std::abs(vel_model[i] - s_last_logged_vel[i]) > 1e-6)
                    changed = true;
            }
            if (changed)
            {
                int dom_axis = 0;
                double dom_abs = std::abs(vel_model[0]);
                for (int i = 1; i < 6; ++i)
                {
                    const double a = std::abs(vel_model[i]);
                    if (a > dom_abs)
                    {
                        dom_abs = a;
                        dom_axis = i;
                    }
                }
                std::cout << "[hmi:jog] joint_vel_model=" << vel_model.transpose()
                          << " dom_axis=" << dom_axis
                          << " dom_abs=" << dom_abs << std::endl;
                for (int i = 0; i < 6; ++i)
                    s_last_logged_vel[i] = vel_model[i];
                s_last_logged_valid = true;
            }
        }
        return true;
    };
    auto start_rt_cart_jog = [&](const Eigen::VectorXd& twist_input) {
        if (twist_input.size() != 6 || !twist_input.allFinite())
            return false;
        apply_ec_command_profile(true, false);
        Eigen::VectorXd twist = twist_input;
        const double v_lin_max = g_rt_jog_limits.cart_lin_max_m_s.load(std::memory_order_relaxed);
        const double v_ang_max = g_rt_jog_limits.cart_ang_max_rad_s.load(std::memory_order_relaxed);
        const double lin_norm = twist.head<3>().norm();
        const double ang_norm = twist.tail<3>().norm();
        if (lin_norm > v_lin_max && lin_norm > 1e-9)
            twist.head<3>() *= (v_lin_max / lin_norm);
        if (ang_norm > v_ang_max && ang_norm > 1e-9)
            twist.tail<3>() *= (v_ang_max / ang_norm);
        if (twist.cwiseAbs().maxCoeff() <= 1e-6)
        {
            stop_rt_jog(false);
            return true;
        }
        const RtJogMode prev_mode = (RtJogMode)g_rt_jog_cmd.mode.load(std::memory_order_relaxed);
        // Keep cart jog session continuous across axis/direction switch in same mode.
        const bool force_flush = false;
        const bool planner_busy = ctx.arm->Is_Motion_Active() || ctx.arm->Has_Pending_Motion();
        const bool need_mode_switch_flush =
            (prev_mode != RtJogMode::None && prev_mode != RtJogMode::Cartesian);
        const bool release_tail_pending =
            g_rt_jog_release_active.load(std::memory_order_relaxed) ||
            (g_rt_jog_soft_hold_req.load(std::memory_order_relaxed) == 1);
        const bool need_flush_sync =
            force_flush || need_mode_switch_flush || release_tail_pending ||
            (prev_mode == RtJogMode::None && planner_busy);
        const bool start_new_capture = (prev_mode != RtJogMode::Cartesian) || force_flush;
        if (start_new_capture)
        {
            g_rt_jog_dump_pending.store(0, std::memory_order_relaxed);
            if (need_flush_sync)
            {
                g_rt_jog_soft_hold_req.store(0, std::memory_order_relaxed);
                g_rt_jog_release_active.store(false, std::memory_order_relaxed);
                g_rt_jog_soft_flush_req.store(1, std::memory_order_relaxed);
                const Eigen::VectorXd q_meas = ec.Get_Joint_Angle();
                if (q_meas.size() == 6 && q_meas.allFinite())
                {
                    if (ctx.arm->Is_Motion_Active() || ctx.arm->Has_Pending_Motion())
                        ctx.arm->Stop_Motion();
                    ctx.arm->SyncToFeedbackIdle(q_meas, false);
                }
            }
            const bool had_prev_jog_log =
                g_rtlog_enable.load(std::memory_order_relaxed) &&
                (g_rtlog_label.rfind("hmi_jog_joint", 0) == 0 ||
                 g_rtlog_label.rfind("hmi_jog_cart", 0) == 0) &&
                (g_rtlog_n.load(std::memory_order_relaxed) > 0);
            if (had_prev_jog_log)
            {
                g_rtlog_enable.store(false, std::memory_order_relaxed);
                DumpRtLogToCsv(g_rtlog_path);
                std::cout << "[hmi:jog] rollover dump: " << g_rtlog_path << std::endl;
            }
            g_rtlog_n.store(0, std::memory_order_relaxed);
            const std::array<const char*, 6> cart_axis_names{{"X", "Y", "Z", "RX", "RY", "RZ"}};
            const std::string jog_tag = build_jog_trace_tag(twist, cart_axis_names, "hmi_jog_cart");
            g_rtlog_label = jog_tag;
            g_rtlog_path = MakeTimestampedCsvName("rt_" + jog_tag);
            g_rtlog_enable.store(true, std::memory_order_relaxed);
            std::cout << "[rtlog] capture start: " << g_rtlog_path
                      << " label=" << g_rtlog_label << std::endl;
        }
        for (int i = 0; i < 6; ++i)
            g_rt_jog_cmd.cart_twist_base[i].store(twist[i], std::memory_order_relaxed);
        g_rt_jog_cmd.last_update_ms.store(SteadyNowMs(), std::memory_order_relaxed);
        g_rt_jog_cmd.mode.store((int)RtJogMode::Cartesian, std::memory_order_relaxed);
        return true;
    };
    auto update_hmi_preview_stream = [&](ControlSource src_now, int mode_now) {
        static bool preview_mode_logged = false;
        static bool preview_disable_logged = false;
        static bool preview_ecat_guard_logged = false;
        static bool preview_missing_warned = false;
        static int preview_fail_streak = 0;
        static bool preview_retry_exhausted = false;
        if (!preview_mode_logged)
        {
            std::cout << "[HMI] preview camera mode="
                      << (hmi_preview_enable ? "auto_connect" : "disabled")
                      << " (set HMI_PREVIEW_ENABLE=0/1)\n";
            preview_mode_logged = true;
        }
        if (!hmi_preview_enable)
        {
            if (!preview_disable_logged)
            {
                std::cout << "[HMI] preview camera disabled (HMI_PREVIEW_ENABLE=0)\n";
                preview_disable_logged = true;
            }
            hmi_preview_camera.reset();
            const bool camera_mode_active = (mode_now == 8) || handeye_calib.active;
            if (!camera_mode_active)
            {
                std::lock_guard<std::mutex> lk(g_ui_st.m);
                g_ui_st.camera_connected = false;
            }
            preview_fail_streak = 0;
            preview_retry_exhausted = false;
            preview_missing_warned = false;
            preview_ecat_guard_logged = false;
            return;
        }
        const bool camera_mode_active = (mode_now == 8) || handeye_calib.active;
        const int jog_mode_now = g_rt_jog_cmd.mode.load(std::memory_order_relaxed);
        const bool motion_busy_for_preview =
            ctx.arm->Is_Motion_Active() ||
            ctx.arm->Has_Pending_Motion() ||
            (jog_mode_now != (int)RtJogMode::None);
        const bool ecat_ready_for_motion =
            ctx.ec->Get_init_complete_flag() &&
            ctx.ec->Is_Process_Data_Ready();
        const bool preview_allowed = (src_now == ControlSource::HMI) &&
                                     (mode_now != 8) &&
                                     !handeye_calib.active;
        const auto now = std::chrono::steady_clock::now();
        auto schedule_preview_retry = [&](const std::string& reason_text) {
            hmi_preview_camera.reset();
            {
                std::lock_guard<std::mutex> lk(g_ui_st.m);
                g_ui_st.camera_connected = false;
            }
            preview_missing_warned = true;
            preview_fail_streak = std::max(1, preview_fail_streak + 1);
            const int backoff_pow = std::min(preview_fail_streak - 1, 6);
            int backoff_s = hmi_preview_retry_base_s;
            for (int i = 0; i < backoff_pow; ++i)
                backoff_s = std::min(hmi_preview_retry_max_s, backoff_s * 2);
            hmi_preview_retry_after = now + std::chrono::seconds(backoff_s);
            if (hmi_preview_max_retries > 0 && preview_fail_streak >= hmi_preview_max_retries)
            {
                preview_retry_exhausted = true;
                std::cerr << "[HMI] preview camera disabled after "
                          << preview_fail_streak
                          << " failed probe(s); set HMI_PREVIEW_ENABLE=0 or restart app to retry."
                          << std::endl;
                return;
            }
            std::cerr << "[HMI] preview camera unavailable: " << reason_text
                      << " (auto-retry in " << backoff_s << "s, fail_streak=" << preview_fail_streak << ")"
                      << std::endl;
        };
        if (!preview_allowed)
        {
            hmi_preview_camera.reset();
            if (!camera_mode_active)
            {
                std::lock_guard<std::mutex> lk(g_ui_st.m);
                g_ui_st.camera_connected = false;
            }
            preview_missing_warned = false;
            preview_fail_streak = 0;
            preview_retry_exhausted = false;
            preview_ecat_guard_logged = false;
            return;
        }
        if (!hmi_preview_allow_when_ecat_ready && ecat_ready_for_motion)
        {
            if (!preview_ecat_guard_logged)
            {
                std::cout << "[HMI] preview probe paused while EtherCAT is ready "
                          << "(set HMI_PREVIEW_ALLOW_WHEN_ECAT_READY=1 to override)\n";
                preview_ecat_guard_logged = true;
            }
            hmi_preview_camera.reset();
            {
                std::lock_guard<std::mutex> lk(g_ui_st.m);
                g_ui_st.camera_connected = false;
            }
            return;
        }
        preview_ecat_guard_logged = false;
        if (motion_busy_for_preview)
        {
            // Avoid potential camera SDK blocking calls while motion/jog is active.
            return;
        }
        if (preview_retry_exhausted)
            return;

        if (!hmi_preview_camera && now >= hmi_preview_retry_after)
        {
            try
            {
                hmi_preview_camera = std::make_unique<LuminWaveD3CRGBD>();
                hmi_preview_camera->StartStream();
                hmi_preview_last_frame = now - std::chrono::seconds(1);
                if (preview_missing_warned || preview_fail_streak > 0)
                    std::cout << "[HMI] preview camera connected.\n";
                preview_missing_warned = false;
                preview_fail_streak = 0;
            }
            catch (const std::exception& e)
            {
                schedule_preview_retry(e.what());
                return;
            }
            catch (...)
            {
                schedule_preview_retry("unknown exception");
                return;
            }
        }

        if (!hmi_preview_camera || now - hmi_preview_last_frame < std::chrono::milliseconds(180))
            return;

        cv::Mat rgb_preview;
        cv::Mat depth_preview;
        hmi_preview_camera->Get_Image(rgb_preview, depth_preview);
        PublishHmiCameraFrame(rgb_preview);
        {
            std::lock_guard<std::mutex> lk(g_ui_st.m);
            g_ui_st.camera_connected = !rgb_preview.empty();
        }
        hmi_preview_last_frame = now;

        if (rgb_preview.empty())
        {
            schedule_preview_retry("frame empty");
        }
    };
    auto should_enable_case_rtlog = [&](int mode_value) -> bool {
        // Avoid gigantic idle/vision captures with no motion; keep rtlog focused on motion cases.
        if (mode_value == 0 || mode_value == 8 || mode_value == 400)
            return false;
        return mode_value >= 0;
    };
    apply_hmi_speed_pct(20);
    bool estop_main_applied = false;
    bool idle_fault_hold_reported = false;
    while (!g_stop_requested.load())
    {
        // ---- PLC comm status ----
        PLCCommWorker::Stats sPLC_STS = plc_worker.GetStats();
        if (sPLC_STS.last_errno != 0)
        //    std::cout << "Get PLC eRROR: " << sPLC_STS.last_errno << std::endl;
        // 调试忽略
        // ---- HMI: consume source selection ----
        {
            const int src_req = g_ui_cmd.src_req.exchange(-1, std::memory_order_relaxed);
            if (src_req == (int)ControlSource::AutoPLC || src_req == (int)ControlSource::HMI)
            {
                g_control_source.store(src_req, std::memory_order_relaxed);
                if (src_req == (int)ControlSource::AutoPLC)
                {
                    // leaving HMI: disable HMI motion gate
                    g_hmi_motion_enabled.store(false, std::memory_order_relaxed);
                    stop_rt_jog(true);
                    hmi_force_case = -1;
                }
            }
        }

        const ControlSource src = (ControlSource)g_control_source.load(std::memory_order_relaxed);
        const bool estop_latched = g_e_stop_latched.load(std::memory_order_relaxed);
        bool idle_fault_hold = g_idle_fault_hold.load(std::memory_order_relaxed);
        if (idle_fault_hold && !estop_latched)
        {
            const uint64_t now_ms = SteadyNowMs();
            const uint64_t hold_until_ms = g_idle_fault_hold_until_ms.load(std::memory_order_relaxed);
            const bool fault_now = ec.Has_Fault();
            if (!fault_now && hold_until_ms > 0 && now_ms >= hold_until_ms)
            {
                g_idle_fault_hold.store(false, std::memory_order_relaxed);
                g_idle_fault_hold_until_ms.store(0, std::memory_order_relaxed);
                idle_fault_hold = false;
                std::cout << "[safety] idle fault hold auto released after cooldown; retry DS402 auto recovery." << std::endl;
            }
        }
        ec.Set_Safety_Hold(estop_latched || idle_fault_hold);
        if (idle_fault_hold && !estop_latched)
        {
            g_motion_ready.store(false, std::memory_order_relaxed);
            if (!idle_fault_hold_reported)
            {
                std::cout << "[safety] idle fault hold active: auto re-enable temporarily blocked until cooldown or clear_fault." << std::endl;
                idle_fault_hold_reported = true;
            }
        }
        else
        {
            idle_fault_hold_reported = false;
        }
        if (estop_latched)
        {
            g_motion_ready.store(false, std::memory_order_relaxed);
            if (!estop_main_applied)
            {
                const Eigen::VectorXd q_meas = ec.Get_Joint_Angle();
                ctx.arm->Request_Stop_RT();
                ctx.arm->Stop_Motion();
                if (q_meas.size() == 6 && q_meas.allFinite())
                    ctx.arm->SyncToFeedbackIdle(q_meas, true);
                g_rtlog_enable.store(false, std::memory_order_relaxed);
                g_hmi_motion_enabled.store(false, std::memory_order_relaxed);
                stop_rt_jog(true);
                reset_handeye_calibration();
                std::cout << "[safety] E-STOP latched: motion disabled and queue cleared." << std::endl;
                estop_main_applied = true;
            }
            g_ui_cmd.start_req.store(0, std::memory_order_relaxed);
            g_ui_cmd.stop_req.store(0, std::memory_order_relaxed);
            g_ui_cmd.movej_req.store(0, std::memory_order_relaxed);
            g_ui_cmd.movel_req.store(0, std::memory_order_relaxed);
            g_ui_cmd.plc_case_req.store(0, std::memory_order_relaxed);
            g_ui_cmd.handeye_record_req.store(0, std::memory_order_relaxed);
            g_ui_cmd.jog_joint_start_req.store(0, std::memory_order_relaxed);
            g_ui_cmd.jog_cart_start_req.store(0, std::memory_order_relaxed);
            g_ui_cmd.jog_stop_req.store(0, std::memory_order_relaxed);
            hmi_force_case = -1;
            std::lock_guard<std::mutex> lk(g_ui_st.m);
            g_ui_st.last_errno = -9001;
            g_ui_st.moving = false;
        }
        else
        {
            estop_main_applied = false;
        }

        // ---- HMI: Stop (always allowed) ----
        if (g_ui_cmd.stop_req.exchange(0, std::memory_order_relaxed) == 1)
        {
            Eigen::VectorXd q_meas = ec.Get_Joint_Angle();
            ctx.arm->Stop_Motion();
            if (q_meas.size() == 6 && q_meas.allFinite())
                ctx.arm->SyncToFeedbackIdle(q_meas, false);
            // stop logging (optional safety)
            g_rtlog_enable.store(false, std::memory_order_relaxed);
            g_hmi_motion_enabled.store(false, std::memory_order_relaxed);
            stop_rt_jog(true);
            reset_handeye_calibration();
            g_ui_cmd.handeye_record_req.store(0, std::memory_order_relaxed);
            hmi_force_case = -1;

            std::lock_guard<std::mutex> lk(g_ui_st.m);
            g_ui_st.last_errno = g_e_stop_latched.load(std::memory_order_relaxed) ? -9001 : 0;
            g_ui_st.moving = false;
        }

        if (g_ui_cmd.clear_fault_req.exchange(0, std::memory_order_relaxed) == 1)
        {
            // Clear-fault is an operator-confirmed recovery action.
            // Release E-STOP latch so EtherCAT RT can enter DS402 fault-reset path (0x0080 pulse),
            // while keeping motion disabled until user explicitly starts again.
            g_e_stop_latched.store(false, std::memory_order_relaxed);
            g_idle_fault_hold.store(false, std::memory_order_relaxed);
            g_idle_fault_hold_until_ms.store(0, std::memory_order_relaxed);
            g_hmi_motion_enabled.store(false, std::memory_order_relaxed);
            g_motion_ready.store(false, std::memory_order_relaxed);
            ec.Set_Safety_Hold(false);

            Eigen::VectorXd q_meas = ec.Get_Joint_Angle();
            ctx.arm->Stop_Motion();
            if (q_meas.size() == 6 && q_meas.allFinite())
                ctx.arm->Reset_Position_Control(q_meas);
            else
                ctx.arm->Reset_Position_Control();
            g_rtlog_enable.store(false, std::memory_order_relaxed);
            stop_rt_jog(true);
            reset_handeye_calibration();
            g_ui_cmd.handeye_record_req.store(0, std::memory_order_relaxed);
            g_ui_cmd.start_req.store(0, std::memory_order_relaxed);
            g_ui_cmd.movej_req.store(0, std::memory_order_relaxed);
            g_ui_cmd.movel_req.store(0, std::memory_order_relaxed);
            g_ui_cmd.plc_case_req.store(0, std::memory_order_relaxed);
            hmi_force_case = -1;

            std::lock_guard<std::mutex> lk(g_ui_st.m);
            g_ui_st.last_errno = 0;
            g_ui_st.moving = false;
            std::cout << "[safety] clear_fault: released E-STOP latch, safety hold off, waiting DS402 reset/re-enable." << std::endl;
        }

        // ---- HMI: Start/Enable (only meaningful under HMI source) ----
        if (!estop_latched &&
            src == ControlSource::HMI &&
            g_ui_cmd.start_req.exchange(0, std::memory_order_relaxed) == 1)
        {
            Eigen::VectorXd q_meas = ec.Get_Joint_Angle();
            // Start should be non-destructive: only align when runtime is idle.
            if (q_meas.size() == 6 && q_meas.allFinite() &&
                !ctx.arm->Is_Motion_Active() && !ctx.arm->Has_Pending_Motion())
            {
                ctx.arm->SyncToFeedbackIdle(q_meas, false);
            }
            g_hmi_motion_enabled.store(true, std::memory_order_relaxed);
        }

        // ---- HMI: UI mode ----
        {
            const int ui_m = g_ui_cmd.ui_mode_req.exchange(-1, std::memory_order_relaxed);
            if (ui_m == (int)UiMode::Joint || ui_m == (int)UiMode::Cartesian)
            {
                std::lock_guard<std::mutex> lk(g_ui_st.m);
                g_ui_st.ui_mode = (UiMode)ui_m;
            }
        }
        {
            const int speed_pct = g_ui_cmd.speed_pct_req.exchange(-1, std::memory_order_relaxed);
            if (speed_pct >= 0)
                apply_hmi_speed_pct(speed_pct);
        }
        if (!estop_latched &&
            src == ControlSource::HMI &&
            g_hmi_motion_enabled.load(std::memory_order_relaxed))
        {
            const bool jog_stop_now = (g_ui_cmd.jog_stop_req.exchange(0, std::memory_order_relaxed) == 1);
            if (jog_stop_now)
            {
                stop_rt_jog(false);
                g_ui_cmd.jog_joint_start_req.store(0, std::memory_order_relaxed);
                g_ui_cmd.jog_cart_start_req.store(0, std::memory_order_relaxed);
                std::lock_guard<std::mutex> lk(g_ui_st.m);
                g_ui_st.last_errno = 0;
            }
            if (!jog_stop_now &&
                g_ui_cmd.jog_joint_start_req.exchange(0, std::memory_order_relaxed) == 1)
            {
                std::array<double, 6> v_arr{};
                JointCmdSpace v_space = JointCmdSpace::Model;
                {
                    std::lock_guard<std::mutex> lk(g_ui_cmd.m);
                    v_arr = g_ui_cmd.jog_joint_vel;
                    v_space = g_ui_cmd.jog_joint_space;
                }
                Eigen::VectorXd v(6);
                for (int i = 0; i < 6; ++i)
                    v[i] = v_arr[i];
                if (!start_rt_joint_jog(v, v_space))
                {
                    std::lock_guard<std::mutex> lk(g_ui_st.m);
                    g_ui_st.last_errno = -2101;
                }
                else
                {
                    std::lock_guard<std::mutex> lk(g_ui_st.m);
                    g_ui_st.last_errno = 0;
                    g_ui_st.last_hmi_plc_case = 1101;
                }
            }
            if (!jog_stop_now &&
                g_ui_cmd.jog_cart_start_req.exchange(0, std::memory_order_relaxed) == 1)
            {
                std::array<double, 6> tw_arr{};
                {
                    std::lock_guard<std::mutex> lk(g_ui_cmd.m);
                    tw_arr = g_ui_cmd.jog_cart_twist;
                }
                Eigen::VectorXd twist(6);
                for (int i = 0; i < 6; ++i)
                    twist[i] = tw_arr[i];
                if (!start_rt_cart_jog(twist))
                {
                    std::lock_guard<std::mutex> lk(g_ui_st.m);
                    g_ui_st.last_errno = -2102;
                }
                else
                {
                    std::lock_guard<std::mutex> lk(g_ui_st.m);
                    g_ui_st.last_errno = 0;
                    g_ui_st.last_hmi_plc_case = 1102;
                }
            }
        }
        else
        {
            const bool jog_stop_now =
                (g_ui_cmd.jog_stop_req.exchange(0, std::memory_order_relaxed) == 1);
            const bool dropped_joint_start =
                (g_ui_cmd.jog_joint_start_req.exchange(0, std::memory_order_relaxed) == 1);
            const bool dropped_cart_start =
                (g_ui_cmd.jog_cart_start_req.exchange(0, std::memory_order_relaxed) == 1);
            if (jog_stop_now)
            {
                stop_rt_jog(false);
                g_ui_cmd.jog_joint_start_req.store(0, std::memory_order_relaxed);
                g_ui_cmd.jog_cart_start_req.store(0, std::memory_order_relaxed);
            }
            else if (dropped_joint_start || dropped_cart_start)
            {
                // Drop early jog-start while HMI is not armed instead of injecting
                // a synthetic soft-stop/release sequence.
                g_ui_cmd.jog_joint_start_req.store(0, std::memory_order_relaxed);
                g_ui_cmd.jog_cart_start_req.store(0, std::memory_order_relaxed);
            }
        }
        {
            // Guard against stale/watchdog-stop paths that clear RT jog mode without passing
            // through stop_rt_jog(): restore default EtherCAT shaping/deadband profile.
            const int jog_mode_rt = g_rt_jog_cmd.mode.load(std::memory_order_relaxed);
            if (jog_mode_rt == (int)RtJogMode::None && ec_jog_profile_active)
            {
                const bool jog_release_active = g_rt_jog_release_active.load(std::memory_order_relaxed);
                const bool keep_jog_profile_idle_hmi =
                    !jog_release_active &&
                    (src == ControlSource::HMI) &&
                    g_hmi_motion_enabled.load(std::memory_order_relaxed) &&
                    !g_e_stop_latched.load(std::memory_order_relaxed) &&
                    !ctx.arm->Is_Motion_Active() &&
                    !ctx.arm->Has_Pending_Motion();
                if (!jog_release_active && !keep_jog_profile_idle_hmi)
                    apply_ec_command_profile(false, false);
            }
            if (g_rt_jog_dump_pending.load(std::memory_order_relaxed) == 1 &&
                jog_mode_rt == (int)RtJogMode::None &&
                !g_rt_jog_release_active.load(std::memory_order_relaxed))
            {
                const bool jog_log_active =
                    g_rtlog_enable.load(std::memory_order_relaxed) &&
                    (g_rtlog_label.rfind("hmi_jog_joint", 0) == 0 ||
                     g_rtlog_label.rfind("hmi_jog_cart", 0) == 0);
                g_rt_jog_dump_pending.store(0, std::memory_order_relaxed);
                if (jog_log_active)
                {
                    const size_t rows = g_rtlog_n.load(std::memory_order_relaxed);
                    g_rtlog_enable.store(false, std::memory_order_relaxed);
                    if (rows > 0)
                    {
                        DumpRtLogToCsv(g_rtlog_path);
                        std::cout << "[hmi:jog] dump: " << g_rtlog_path << std::endl;
                    }
                }
            }
        }
        if (!estop_latched &&
            src == ControlSource::HMI &&
            g_ui_cmd.plc_case_req.exchange(0, std::memory_order_relaxed) == 1)
        {
            stop_rt_jog(true);
            g_ui_cmd.jog_joint_start_req.store(0, std::memory_order_relaxed);
            g_ui_cmd.jog_cart_start_req.store(0, std::memory_order_relaxed);
            const int requested_case = g_ui_cmd.plc_case_value.load(std::memory_order_relaxed);
            const bool motion_busy_now = ctx.arm->Is_Motion_Active() || ctx.arm->Has_Pending_Motion();
            // Industrial behavior: while cartesian HMI cases are in progress, reject new trigger
            // at ingress (don't preempt, don't mode-switch dump current trajectory).
            if ((requested_case == 102 || requested_case == 103 ||
                 requested_case == 10010 || requested_case == 10020 || requested_case == 10030) &&
                motion_busy_now)
            {
                hmi_force_case = -1;
                std::lock_guard<std::mutex> lk(g_ui_st.m);
                g_ui_st.last_hmi_plc_case = requested_case;
                g_ui_st.last_errno = -2205; // cart_case_busy_rejected
            }
            else if (requested_case == 400 && handeye_calib.active)
            {
                hmi_force_case = -1;
                std::lock_guard<std::mutex> lk(g_ui_st.m);
                g_ui_st.last_hmi_plc_case = requested_case;
                g_ui_st.last_errno = -4014; // handeye_busy_rejected
            }
            else
            {
                hmi_force_case = requested_case;
                last_mode = -1;
                std::lock_guard<std::mutex> lk(g_ui_st.m);
                g_ui_st.last_hmi_plc_case = hmi_force_case;
                g_ui_st.last_errno = 0;
            }
        }

        // ---- RT log controls (handled here to avoid IO in web thread) ----
        if (g_ui_cmd.rtlog_start_req.exchange(0, std::memory_order_relaxed) == 1)
        {
            g_rtlog_n.store(0, std::memory_order_relaxed);
            g_rtlog_label = "hmi_manual";
            g_rtlog_path = MakeTimestampedCsvName("rt_hmi");
            g_rtlog_enable.store(true, std::memory_order_relaxed);
        }
        if (g_ui_cmd.rtlog_stop_req.exchange(0, std::memory_order_relaxed) == 1)
        {
            g_rtlog_enable.store(false, std::memory_order_relaxed);
        }
        if (g_ui_cmd.rtlog_dump_req.exchange(0, std::memory_order_relaxed) == 1)
        {
            // Dump latest log buffer to CSV (keep last g_rtlog_path)
            DumpRtLogToCsv(g_rtlog_path);
        }

        // ---- Select mode source ----
        if (chained_case_override >= 0)
        {
            mode = chained_case_override;
            chained_case_override = -1;
        }
        else if (src == ControlSource::AutoPLC)
        {
            mode = plc_worker.Mode();
        }
        else
        {
            mode = hmi_force_case;
            // HMI PLC-case commands are one-shot triggers.
            // Keep motion execution/settle tracking in begin_motion_tracking instead of
            // replaying the same case every main-loop cycle.
            hmi_force_case = -1;
        }
        if (estop_latched)
            mode = 0;
        update_hmi_preview_stream(src, mode);
        const bool handeye_record_req = (g_ui_cmd.handeye_record_req.exchange(0, std::memory_order_relaxed) == 1);
        if (handeye_record_req && !estop_latched)
        {
            if (handeye_calib.active && handeye_calib.manual_mode)
            {
                handeye_calib.manual_capture_pending = true;
            }
            else if (!handeye_calib.active)
            {
                std::lock_guard<std::mutex> lk(g_ui_st.m);
                g_ui_st.last_errno = -4004;
            }
        }

        // ---- HMI direct commands (MoveJ/MoveL) ----
        if (!estop_latched &&
            src == ControlSource::HMI &&
            g_hmi_motion_enabled.load(std::memory_order_relaxed))
        {
            if (g_ui_cmd.movej_req.exchange(0, std::memory_order_relaxed) == 1)
            {
                std::array<double, 6> q_arr{};
                JointCmdSpace q_space = JointCmdSpace::Model;
                {
                    std::lock_guard<std::mutex> lk(g_ui_cmd.m);
                    q_arr = g_ui_cmd.q_tgt;
                    q_space = g_ui_cmd.q_tgt_space;
                }
                Eigen::VectorXd q_tgt(6);
                for (int i = 0; i < 6; ++i)
                    q_tgt[i] = q_arr[i];
                const Eigen::VectorXd q_tgt_input = q_tgt;
                if (q_space == JointCmdSpace::Model)
                {
                    try
                    {
                        q_tgt = ctx.arm->ModelToHw(q_tgt_input);
                    }
                    catch (const std::exception& e)
                    {
                        std::cerr << "[hmi:movej] model->hw conversion failed: " << e.what() << "\n";
                        std::lock_guard<std::mutex> lk(g_ui_st.m);
                        g_ui_st.moving = false;
                        g_ui_st.last_errno = -2005;
                        g_ui_st.last_hmi_plc_case = 1001;
                        continue;
                    }
                }

                Eigen::VectorXd q_meas = ec.Get_Joint_Angle();
                if (q_meas.size() == 6 && q_meas.allFinite())
                {
                    const bool busy = ctx.arm->Is_Motion_Active() || ctx.arm->Has_Pending_Motion();
                    if (busy)
                    {
                        // HMI jog should preempt running queue to avoid command stacking/oscillation.
                        ctx.arm->Stop_Motion();
                        ctx.arm->SyncToFeedbackIdle(q_meas, true);
                    }
                    else
                    {
                        ctx.arm->SyncToFeedbackIdle(q_meas, false);
                    }
                }

                bool okh = false;
                bool movej_segmented = false;
                double planned_total_s = 0.0;
                std::string movej_fail_reason;
                if (q_meas.size() == 6 && q_meas.allFinite())
                {
                    okh = try_enqueue_movej_preplanned(q_meas,
                                                       q_tgt,
                                                       "hmi",
                                                       &movej_segmented,
                                                       &planned_total_s,
                                                       &movej_fail_reason);
                }
                if (!okh)
                    okh = ctx.arm->Enqueue_Joint_PTP(q_tgt);
                // HMI direct motion should produce the same analyzable RT trace as PLC-triggered cases.
                g_rtlog_n.store(0, std::memory_order_relaxed);
                g_rtlog_label = "hmi_movej";
                g_rtlog_path = MakeTimestampedCsvName("rt_hmi_movej");
                g_rtlog_enable.store(okh, std::memory_order_relaxed);
                const auto motion_timeout = (planned_total_s > 0.0)
                                                ? timeout_from_plan_total_s(planned_total_s, 8.0, 120.0)
                                                : estimate_timeout_from_joint_delta(q_meas, q_tgt);
                begin_motion_tracking(1001, okh, motion_timeout, &q_tgt, 0.03);
                std::cout << "[hmi:movej] enqueue_ok=" << okh
                          << " preplanned=" << (planned_total_s > 0.0 ? 1 : 0)
                          << " segmented=" << (movej_segmented ? 1 : 0)
                          << " plan_total_s=" << planned_total_s
                          << " q_space=" << (q_space == JointCmdSpace::Model ? "model" : "hw")
                          << " q_input=" << q_tgt_input.transpose()
                          << " q_target_hw=" << q_tgt.transpose()
                          << " timeout_s="
                          << std::chrono::duration<double>(motion_timeout).count()
                          << " reason=" << movej_fail_reason << "\n";
                std::lock_guard<std::mutex> lk(g_ui_st.m);
                g_ui_st.moving = okh;
                g_ui_st.last_errno = okh ? 0 : -2001;
                g_ui_st.last_hmi_plc_case = 1001;
            }
            if (g_ui_cmd.movel_req.exchange(0, std::memory_order_relaxed) == 1)
            {
                std::array<double, 6> p_arr{};
                {
                    std::lock_guard<std::mutex> lk(g_ui_cmd.m);
                    p_arr = g_ui_cmd.p_tgt;
                }
                Eigen::VectorXd pose_tgt(6);
                for (int i = 0; i < 6; ++i)
                    pose_tgt[i] = p_arr[i];

                Eigen::VectorXd q_meas = ec.Get_Joint_Angle();
                if (q_meas.size() == 6 && q_meas.allFinite())
                {
                    const bool busy = ctx.arm->Is_Motion_Active() || ctx.arm->Has_Pending_Motion();
                    if (busy)
                    {
                        // Keep MoveL behavior consistent with MoveJ: avoid queue stacking under rapid HMI commands.
                        ctx.arm->Stop_Motion();
                        ctx.arm->SyncToFeedbackIdle(q_meas, true);
                    }
                    else
                    {
                        ctx.arm->SyncToFeedbackIdle(q_meas, false);
                    }
                }

                bool okh = false;
                double planned_total_s = 0.0;
                std::string selected_path = "none";
                std::string fail_reason;

                const bool q_ok = (q_meas.size() == 6 && q_meas.allFinite());
                Eigen::VectorXd pose_now = Eigen::VectorXd::Zero(6);
                if (q_ok)
                    (void)try_compute_tool_pose(q_meas, &pose_now, "hmi_movel_pose_now");
                const double move_dist_m =
                    (q_ok && pose_now.size() == 6)
                        ? (pose_tgt.head<3>() - pose_now.head<3>()).norm()
                        : 0.0;
                const double rot_req_rad =
                    (q_ok && pose_now.size() == 6)
                        ? (pose_tgt.tail<3>() - pose_now.tail<3>()).norm()
                        : 0.0;

                Eigen::VectorXd q_goal_hw = q_meas;

                if (q_ok)
                {
                    okh = try_enqueue_movel_preplanned_common(q_meas,
                                                              pose_now,
                                                              pose_tgt,
                                                              "hmi_movel_preplanned",
                                                              false,
                                                              &q_goal_hw,
                                                              &planned_total_s,
                                                              &fail_reason);
                    if (okh) {
                        selected_path = "hmi_movel_preplanned";
                    }
                    if (!okh)
                        okh = try_enqueue_movel_preplanned_common(q_meas,
                                                                  pose_now,
                                                                  pose_tgt,
                                                                  "hmi_movel_fast_preplanned",
                                                                  true,
                                                                  &q_goal_hw,
                                                                  &planned_total_s,
                                                                  &fail_reason);
                    if (okh && selected_path == "none") {
                        selected_path = "hmi_movel_fast_preplanned";
                    }
                }
                if (!okh && fail_reason.empty())
                    fail_reason = q_ok ? "no_safe_movel_plan" : "invalid_feedback_q";

                // HMI direct motion should produce the same analyzable RT trace as PLC-triggered cases.
                g_rtlog_n.store(0, std::memory_order_relaxed);
                g_rtlog_label = "hmi_movel";
                g_rtlog_path = MakeTimestampedCsvName("rt_hmi_movel");
                g_rtlog_enable.store(okh, std::memory_order_relaxed);
                const auto motion_timeout =
                    (planned_total_s > 0.0)
                        ? timeout_from_plan_total_s(planned_total_s, 12.0, 180.0)
                        : std::chrono::seconds(30);
                begin_motion_tracking(1002, okh, motion_timeout);
                std::cout << "[hmi:movel] enqueue_ok=" << okh
                          << " path=" << selected_path
                          << " move_dist_m=" << move_dist_m
                          << " rot_req_rad=" << rot_req_rad
                          << " plan_total_s=" << planned_total_s
                          << " timeout_s="
                          << std::chrono::duration<double>(motion_timeout).count()
                          << " reason=" << fail_reason << "\n";
                std::lock_guard<std::mutex> lk(g_ui_st.m);
                g_ui_st.moving = okh;
                g_ui_st.last_errno = okh ? 0 : -2002;
                g_ui_st.last_hmi_plc_case = 1002;
            }
        }

        // ---- publish HMI status at low rate ----
        {
            const auto now_pub = std::chrono::steady_clock::now();
            if (now_pub - last_status_pub > std::chrono::milliseconds(150))
            {
                last_status_pub = now_pub;
                q_current = ec.Get_Joint_Angle();
                Eigen::VectorXd q_model_current;
                if (q_current.size() == 6 && q_current.allFinite())
                {
                    (void)try_compute_tool_pose(q_current, &pose, "status_pub");
                    try
                    {
                        q_model_current = arm.HwToModel(q_current);
                    }
                    catch (...)
                    {
                        q_model_current.resize(0);
                    }
                }
                std::array<EtherCATMaster::AxisDiag, EtherCATMaster::AXES> ec_diag{};
                EtherCATMaster::CommFaultDiagnosis ec_fault_diag{};
                const bool diag_ok = ec.Get_Axis_Diag(ec_diag);
                const bool comm_diag_ok = ec.Get_Comm_Fault_Diagnosis(ec_fault_diag);
                const int jog_mode_raw = g_rt_jog_cmd.mode.load(std::memory_order_relaxed);
                const uint64_t jog_last_ms = g_rt_jog_cmd.last_update_ms.load(std::memory_order_relaxed);
                const uint64_t now_ms = SteadyNowMs();
                const bool jog_active = (jog_mode_raw != (int)RtJogMode::None) &&
                                        (jog_last_ms > 0) &&
                                        (now_ms >= jog_last_ms) &&
                                        (now_ms - jog_last_ms <= hmi_state_jog_active_timeout_ms);
                const double jog_sigma = g_rt_jog_sigma.load(std::memory_order_relaxed);
                const bool estop_pub = g_e_stop_latched.load(std::memory_order_relaxed);
                const bool feedback_ready = (q_current.size() == 6 && q_current.allFinite());
                const bool process_ready = ec.Is_Process_Data_Ready();
                const bool init_ready = ec.Get_init_complete_flag();
                const bool fault_active = ec.Has_Fault();
                const bool comm_fault_active = comm_diag_ok ? ec_fault_diag.comm_fault_active : fault_active;
                const bool motion_ready = feedback_ready && process_ready && init_ready &&
                                          !fault_active && !estop_pub;
                g_feedback_ready.store(feedback_ready, std::memory_order_relaxed);
                g_motion_ready.store(motion_ready, std::memory_order_relaxed);

                std::lock_guard<std::mutex> lk(g_ui_st.m);
                g_ui_st.src = src;
                g_ui_st.hmi_motion_enabled = g_hmi_motion_enabled.load(std::memory_order_relaxed);
                g_ui_st.e_stop_latched = estop_pub;
                g_ui_st.plc_mode = plc_worker.Mode();
                g_ui_st.plc_errno = sPLC_STS.last_errno;
                g_ui_st.rtlog_enable = g_rtlog_enable.load(std::memory_order_relaxed);
                g_ui_st.rtlog_n = g_rtlog_n.load(std::memory_order_relaxed);
                g_ui_st.rtlog_path = g_rtlog_path;
                g_ui_st.rtlog_label = g_rtlog_label;
                g_ui_st.jog_active = jog_active;
                g_ui_st.jog_mode = jog_active ? jog_mode_raw : (int)RtJogMode::None;
                g_ui_st.jog_sigma = jog_sigma;
                g_ui_st.feedback_ready = feedback_ready;
                g_ui_st.motion_ready = motion_ready;
                g_ui_st.ec_comm_fault_active = comm_fault_active;
                g_ui_st.ec_fault_axis = comm_diag_ok ? ec_fault_diag.fault_axis : ec.Last_Fault_Axis();
                g_ui_st.ec_fault_cause = comm_diag_ok ? (int)ec_fault_diag.cause : (int)EtherCATMaster::CommFaultCause::unknown;
                g_ui_st.ec_fault_cause_text = EtherCATMaster::CommFaultCauseToString(
                    comm_diag_ok ? ec_fault_diag.cause : EtherCATMaster::CommFaultCause::unknown);
                g_ui_st.ec_fault_flags = comm_diag_ok ? ec_fault_diag.cause_flags : 0u;
                g_ui_st.ec_fault_hw_score = comm_diag_ok ? ec_fault_diag.hw_score : 0u;
                g_ui_st.ec_fault_sw_score = comm_diag_ok ? ec_fault_diag.sw_score : 0u;
                g_ui_st.ec_rt_lag_ns = comm_diag_ok ? (long long)ec_fault_diag.rt_cycle_lag_ns : 0LL;
                g_ui_st.motion_active = arm.Is_Motion_Active();
                g_ui_st.motion_pending = arm.Has_Pending_Motion();
                // Include pending planner queue in "moving" to avoid HMI false-idle races.
                g_ui_st.moving =
                    (g_ui_st.motion_active || g_ui_st.motion_pending || jog_active) && !estop_pub;
                for (int i = 0; i < 6; ++i)
                    g_ui_st.q_meas[i] = (q_current.size() == 6 ? q_current[i] : 0.0);
                for (int i = 0; i < 6; ++i)
                    g_ui_st.q_model[i] = (q_model_current.size() == 6 ? q_model_current[i] : g_ui_st.q_meas[i]);
                for (int i = 0; i < 6; ++i)
                    g_ui_st.tool_pose[i] = (pose.size() == 6 ? pose[i] : 0.0);
                for (int i = 0; i < 6; ++i)
                {
                    g_ui_st.ec_status_word[i] = diag_ok ? ec_diag[i].status_word : 0u;
                    g_ui_st.ec_mode_display[i] = diag_ok ? (int)ec_diag[i].mode_display : 0;
                    g_ui_st.ec_error_code[i] = diag_ok ? ec_diag[i].error_code : 0u;
                    g_ui_st.ec_following_error[i] = diag_ok ? ec_diag[i].following_error : 0;
                }
            }
        }
        // ---- RT log controls (handled here to avoid IO in web thread) ----
        if (g_ui_cmd.rtlog_start_req.exchange(0, std::memory_order_relaxed) == 1)
        {
            g_rtlog_n.store(0, std::memory_order_relaxed);
            g_rtlog_label = "hmi_manual";
            g_rtlog_path = MakeTimestampedCsvName("rt_hmi");
            g_rtlog_enable.store(true, std::memory_order_relaxed);
        }
        if (g_ui_cmd.rtlog_stop_req.exchange(0, std::memory_order_relaxed) == 1)
        {
            g_rtlog_enable.store(false, std::memory_order_relaxed);
        }
        if (g_ui_cmd.rtlog_dump_req.exchange(0, std::memory_order_relaxed) == 1)
        {
            // Dump latest log buffer to CSV (keep last g_rtlog_path)
            DumpRtLogToCsv(g_rtlog_path);
        }
        // ---- run PLC case state machine only when mode is valid and changed ----
        if (mode >= 0 && mode != last_mode)
        {
            ok_enqueue = false;
            cmd_runsts = false;
            motion_started = false;
            tracked_motion_mode = -1;
            if (mode != 0 && !g_motion_ready.load(std::memory_order_relaxed))
            {
                const auto now_pending_log = std::chrono::steady_clock::now();
                if (now_pending_log - last_mode_pending_log > std::chrono::milliseconds(500))
                {
                    std::cerr << "[MAIN] mode switch pending: motion_not_ready, mode=" << mode << "\n";
                    last_mode_pending_log = now_pending_log;
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(10));
                continue;
            }
            q_current = ec.Get_Joint_Angle();
            const bool mode_feedback_ready = (q_current.size() == 6 && q_current.allFinite());
            if (mode_feedback_ready)
            {
                (void)try_compute_tool_pose(q_current, &pose, "mode_switch");
                log_joint_space_consistency(q_current, "mode_enter");
            }
            else
            {
                pose = Eigen::VectorXd::Zero(6);
                if (mode != 0)
                {
                    const auto now_pending_log = std::chrono::steady_clock::now();
                    if (now_pending_log - last_mode_pending_log > std::chrono::milliseconds(500))
                    {
                        std::cerr << "[MAIN] mode switch pending: feedback not ready, mode=" << mode << "\n";
                        last_mode_pending_log = now_pending_log;
                    }
                    std::this_thread::sleep_for(std::chrono::milliseconds(10));
                    continue;
                }
            }
            std::cout << "[MAIN] PLC command is: " << mode << std::endl;
            const bool had_rtlog = g_rtlog_enable.load(std::memory_order_relaxed);
            const size_t prev_rows = g_rtlog_n.load(std::memory_order_relaxed);
            if (had_rtlog && prev_rows > 0)
            {
                g_rtlog_enable.store(false, std::memory_order_relaxed);
                DumpRtLogToCsv(g_rtlog_path);
                std::cout << "[main] mode switch dumped: " << g_rtlog_path << std::endl;
            }
            if (should_enable_case_rtlog(mode))
            {
                g_rtlog_n.store(0, std::memory_order_relaxed);
                g_rtlog_label = "case_" + std::to_string(mode);
                g_rtlog_path = MakeTimestampedCsvName("rt_trajectory");
                g_rtlog_enable.store(true, std::memory_order_relaxed);
                std::cout << "[rtlog] capture start: " << g_rtlog_path
                          << " label=" << g_rtlog_label << std::endl;
            }
            else
            {
                g_rtlog_enable.store(false, std::memory_order_relaxed);
                g_rtlog_label = (mode == 0) ? "idle" : ("case_" + std::to_string(mode));
            }
            cmdstart = std::chrono::steady_clock::now();
            if (mode != 8)
            {
                vision_camera.reset();
                vision_detector.reset();
            }
            
            switch (mode)
            {
            case 0:
            {
                OutPut_Error_Log("The System is Idle");
                std::this_thread::sleep_for(std::chrono::milliseconds(10));
                break;
            }
            default:
                break;

            case 8: // 启动相机捕捉，内部用，不对外
            {
                std::cout << "[VISION] start vision test" << std::endl;
                hmi_preview_camera.reset();
                vision_done = false;
                recognise_pose_valid = false;
                vision_start = std::chrono::steady_clock::now();
                vision_state = VisionRuntimeState{};

                try
                {
                    vision_camera = std::make_unique<LuminWaveD3CRGBD>();
                    vision_detector = std::make_unique<OnnxRuntimeYOLO>(
                        ONNXRUNTIME_MODEL_DIR,
                        std::vector<std::string>{"circle"},
                        0.1,
                        0.1,
                        false);
                }
                catch (const std::exception& e)
                {
                    std::cerr << "[VISION] init exception: " << e.what() << std::endl;
                    vision_camera.reset();
                    vision_detector.reset();
                }
                catch (...)
                {
                    std::cerr << "[VISION] init unknown exception" << std::endl;
                    vision_camera.reset();
                    vision_detector.reset();
                }

                last_mode = mode;
                break;
            }
            case 101:
            { // 关节运动

                q_current = ec.Get_Joint_Angle();
                if (q_current.size() != 6 || !q_current.allFinite())
                {
                    std::cerr << "[main:case 101] invalid q feedback, skip enqueue.\n";
                    begin_motion_tracking(mode, false, std::chrono::seconds(1));
                    break;
                }
                if (q_current.size() == 6 && q_current.allFinite())
                {
                    const bool busy = ctx.arm->Is_Motion_Active() || ctx.arm->Has_Pending_Motion();
                    if (src == ControlSource::HMI && busy)
                    {
                        // case101 is used for jog-like operation on HMI: preempt old queue first.
                        ctx.arm->Stop_Motion();
                        ctx.arm->SyncToFeedbackIdle(q_current, true);
                    }
                    else if (!busy)
                    {
                        ctx.arm->SyncToFeedbackIdle(q_current, false);
                    }
                }
                std::cout << "[main:case 101] The Robot Joints Angle Are:=" << q_current.transpose() << "\n";
                (void)try_compute_tool_pose(q_current, &pose, "case101_pose");
                std::cout << "[main:case 101] The Tool Pose is" << pose.transpose() << "\n";
                if (src == ControlSource::HMI)
                {
                    std::array<double, 6> q_arr{};
                    JointCmdSpace q_space = JointCmdSpace::Model;
                    {
                        std::lock_guard<std::mutex> lk(g_ui_cmd.m);
                        q_arr = g_ui_cmd.q_tgt;
                        q_space = g_ui_cmd.q_tgt_space;
                    }
                    q_Target.resize(6);
                    for (int i = 0; i < 6; ++i)
                        q_Target[i] = q_arr[i];
                    const Eigen::VectorXd q_input = q_Target;
                    if (q_space == JointCmdSpace::Model)
                    {
                        try
                        {
                            q_Target = ctx.arm->ModelToHw(q_input);
                        }
                        catch (const std::exception& e)
                        {
                            std::cerr << "[main:case 101] model->hw conversion failed: " << e.what() << "\n";
                            begin_motion_tracking(mode, false, std::chrono::seconds(1));
                            std::lock_guard<std::mutex> lk(g_ui_st.m);
                            g_ui_st.last_errno = -1015;
                            g_ui_st.last_hmi_plc_case = mode;
                            break;
                        }
                    }
                    std::cout << "[main:case 101] q_space=" << (q_space == JointCmdSpace::Model ? "model" : "hw")
                              << " q_input=" << q_input.transpose()
                              << " q_target_hw=" << q_Target.transpose() << "\n";
                }
                else
                {
                    q_Target = q_current;
                    q_Target(0) += 0.2;
                }
                p_Target = pose;
                bool enqueue_ok = false;
                bool movej_segmented = false;
                double planned_total_s = 0.0;
                std::string movej_fail_reason;
                if (q_current.size() == 6 && q_current.allFinite())
                {
                    enqueue_ok = try_enqueue_movej_preplanned(q_current,
                                                              q_Target,
                                                              "case101",
                                                              &movej_segmented,
                                                              &planned_total_s,
                                                              &movej_fail_reason);
                }
                if (!enqueue_ok)
                    enqueue_ok = ctx.arm->Enqueue_Joint_PTP(q_Target);
                std::cout << "[case101] Enqueue_Joint_PTP ok=" << enqueue_ok
                          << " preplanned=" << (planned_total_s > 0.0 ? 1 : 0)
                          << " segmented=" << (movej_segmented ? 1 : 0)
                          << " plan_total_s=" << planned_total_s
                          << " reason=" << movej_fail_reason
                          << " q_target=" << q_Target.transpose() << "\n";

                last_mode = mode;
                const auto timeout_case101 =
                    (planned_total_s > 0.0)
                        ? timeout_from_plan_total_s(planned_total_s, 8.0, 120.0)
                        : estimate_timeout_from_joint_delta(q_current, q_Target);
                begin_motion_tracking(mode, enqueue_ok, timeout_case101, &q_Target, 0.03);
                break;
            }
            case 102:
            {
                q_current = ec.Get_Joint_Angle();
                if (q_current.size() != 6 || !q_current.allFinite())
                {
                    std::cerr << "[main:case 102] invalid q feedback, skip enqueue.\n";
                    begin_motion_tracking(mode, false, std::chrono::seconds(1));
                    break;
                }
                const bool busy_case102 = ctx.arm->Is_Motion_Active() || ctx.arm->Has_Pending_Motion();
                if (busy_case102)
                {
                    // Hard reject any new case102 request while queue is active/pending.
                    // This prevents mode preemption-induced stop/shake on hardware.
                    std::cout << "[main:case 102] busy_hard_reject active="
                              << (ctx.arm->Is_Motion_Active() ? 1 : 0)
                              << " pending=" << (ctx.arm->Has_Pending_Motion() ? 1 : 0)
                              << "\n";
                    begin_motion_tracking(mode, false, std::chrono::milliseconds(120));
                    if (src == ControlSource::HMI)
                    {
                        std::lock_guard<std::mutex> lk(g_ui_st.m);
                        g_ui_st.last_errno = -2205;
                    }
                    break;
                }
                ctx.arm->SyncToFeedbackIdle(q_current, false);
                if (!try_compute_tool_pose(q_current, &pose, "case102_pose"))
                {
                    std::cerr << "[main:case 102] fk_failed, skip enqueue.\n";
                    begin_motion_tracking(mode, false, std::chrono::milliseconds(300));
                    if (src == ControlSource::HMI)
                    {
                        std::lock_guard<std::mutex> lk(g_ui_st.m);
                        g_ui_st.last_errno = -2202;
                    }
                    break;
                }
                Eigen::VectorXd p_delta = Eigen::VectorXd::Zero(6);
                if (src == ControlSource::HMI)
                {
                    std::array<double, 6> p_arr{};
                    {
                        std::lock_guard<std::mutex> lk(g_ui_cmd.m);
                        p_arr = g_ui_cmd.p_tgt;
                    }
                    for (int i = 0; i < 6; ++i)
                        p_delta[i] = p_arr[i];
                    // Industrial safety: never silently clamp operator delta.
                    // If beyond configured envelope, reject and report to HMI.
                    const double trans_req = p_delta.head<3>().norm();
                    const double rot_req = p_delta.tail<3>().norm();
                    if ((trans_req > hmi_base_delta_max_m + 1e-9) ||
                        (rot_req > hmi_base_delta_max_rad + 1e-9))
                    {
                        std::cout << "[main:case 102] reject base_delta_over_limit"
                                  << " trans_req=" << trans_req
                                  << " rot_req=" << rot_req
                                  << " limit_trans_m=" << hmi_base_delta_max_m
                                  << " limit_rot_rad=" << hmi_base_delta_max_rad
                                  << "\n";
                        begin_motion_tracking(mode, false, std::chrono::milliseconds(300));
                        std::lock_guard<std::mutex> lk(g_ui_st.m);
                        g_ui_st.last_errno = -2204;
                        break;
                    }
                    if (trans_req < hmi_base_delta_deadband_m &&
                        rot_req < hmi_base_delta_deadband_rad)
                    {
                        // Ignore micro-commands from UI jitter/noise. These tiny deltas can
                        // trigger long low-speed creeping plans and visible periodic ripple.
                        std::cout << "[main:case 102] ignore base_delta_deadband"
                                  << " trans_req=" << trans_req
                                  << " rot_req=" << rot_req
                                  << " deadband_m=" << hmi_base_delta_deadband_m
                                  << " deadband_rad=" << hmi_base_delta_deadband_rad
                                  << "\n";
                        last_mode = mode;
                        begin_motion_tracking(mode, true, std::chrono::milliseconds(120));
                        std::lock_guard<std::mutex> lk(g_ui_st.m);
                        g_ui_st.last_errno = 0;
                        g_ui_st.last_hmi_plc_case = mode;
                        break;
                    }
                }
                else
                {
                    p_delta(0) = -std::min(0.05, kMaxSafeTestTranslationM);
                }

                std::cout << "[main:case 102] q_hw=" << q_current.transpose() << "\n";
                std::cout << "[main:case 102] pose_now=" << pose.transpose() << "\n";
                std::cout << "[main:case 102] base_delta=" << p_delta.transpose() << "\n";
                if (src == ControlSource::HMI)
                {
                    const double trans_norm = p_delta.head<3>().norm();
                    const double rot_norm = p_delta.tail<3>().norm();
                    std::cout << "[main:case 102] base_delta_norm trans_m=" << trans_norm
                              << " rot_rad=" << rot_norm
                              << " limit_trans_m=" << hmi_base_delta_max_m
                              << " limit_rot_rad=" << hmi_base_delta_max_rad
                              << "\n";
                }
                int speed_pct_state = hmi_speed_pct_cached;
                {
                    std::lock_guard<std::mutex> lk(g_ui_st.m);
                    if (g_ui_st.speed_pct >= 10 && g_ui_st.speed_pct <= 100)
                        speed_pct_state = g_ui_st.speed_pct;
                }
                std::cout << "[main:case 102] speed_ctx speed_pct_state=" << speed_pct_state
                          << " speed_scale_state="
                          << std::clamp(static_cast<double>(speed_pct_state) / 100.0,
                                        static_cast<double>(kSpeedPctHardMin) / 100.0, 1.00)
                          << " src=" << ((src == ControlSource::HMI) ? "HMI" : "PLC")
                          << " planner_chain_rev=generic_movel_mainchain_r2"
                          << "\n";
                const Eigen::VectorXd pose_target_req = pose + p_delta;
                Eigen::VectorXd q_goal_hw = q_current;
                double planned_total_s = 0.0;
                std::string fail_reason;
                const bool enqueue_ok = try_enqueue_movel_preplanned_common(q_current,
                                                                            pose,
                                                                            pose_target_req,
                                                                            "case102_generic_MoveL",
                                                                            false,
                                                                            &q_goal_hw,
                                                                            &planned_total_s,
                                                                            &fail_reason);
                if (!enqueue_ok && fail_reason.empty())
                {
                    fail_reason = "generic_movel_plan_failed";
                }

                p_Target = pose_target_req;
                std::cout << "[main:case 102] enqueue_ok=" << enqueue_ok
                          << " path=" << (enqueue_ok ? "case102_generic_MoveL" : "none")
                          << " pose_target_req=" << pose_target_req.transpose()
                          << " pose_target_exec=" << pose_target_req.transpose()
                          << " q_goal_hw=" << q_goal_hw.transpose()
                          << " plan_total_s=" << planned_total_s
                          << " preplanned=" << (enqueue_ok ? 1 : 0)
                          << " reason=" << fail_reason
                          << " motion_active_now=" << ctx.arm->Is_Motion_Active()
                          << std::endl;

                last_mode = mode;
                const auto timeout_case102 =
                    (planned_total_s > 0.0)
                        ? timeout_from_plan_total_s(planned_total_s, 8.0, 120.0)
                        : estimate_timeout_from_joint_delta(q_current, q_goal_hw);
                const bool has_goal_hw =
                    (q_goal_hw.size() == 6 && q_goal_hw.allFinite());
                if (enqueue_ok && has_goal_hw)
                    begin_motion_tracking(mode, enqueue_ok, timeout_case102, &q_goal_hw, 0.04);
                else
                    begin_motion_tracking(mode, enqueue_ok, timeout_case102);
                if (src == ControlSource::HMI)
                {
                    std::lock_guard<std::mutex> lk(g_ui_st.m);
                    // Expose enqueue result to HMI state so operator can distinguish
                    // "request accepted" from "trajectory actually enqueued".
                    g_ui_st.last_errno = enqueue_ok ? 0 : -2202;
                }
                break;
            }
            case 103:
            {
                q_current = ec.Get_Joint_Angle();
                if (q_current.size() != 6 || !q_current.allFinite())
                {
                    std::cerr << "[main:case 103] invalid q feedback, skip enqueue.\n";
                    begin_motion_tracking(mode, false, std::chrono::seconds(1));
                    break;
                }
                const bool busy_case103 = ctx.arm->Is_Motion_Active() || ctx.arm->Has_Pending_Motion();
                if (busy_case103)
                {
                    std::cout << "[main:case 103] busy_hard_reject active="
                              << (ctx.arm->Is_Motion_Active() ? 1 : 0)
                              << " pending=" << (ctx.arm->Has_Pending_Motion() ? 1 : 0)
                              << "\n";
                    begin_motion_tracking(mode, false, std::chrono::milliseconds(120));
                    if (src == ControlSource::HMI)
                    {
                        std::lock_guard<std::mutex> lk(g_ui_st.m);
                        g_ui_st.last_errno = -2205;
                    }
                    break;
                }
                ctx.arm->SyncToFeedbackIdle(q_current, false);
                if (!try_compute_tool_pose(q_current, &pose, "case103_pose"))
                {
                    std::cerr << "[main:case 103] fk_failed, skip enqueue.\n";
                    begin_motion_tracking(mode, false, std::chrono::milliseconds(300));
                    if (src == ControlSource::HMI)
                    {
                        std::lock_guard<std::mutex> lk(g_ui_st.m);
                        g_ui_st.last_errno = -2202;
                    }
                    break;
                }
                Eigen::VectorXd p_delta = Eigen::VectorXd::Zero(6);
                if (src == ControlSource::HMI)
                {
                    std::array<double, 6> p_arr{};
                    {
                        std::lock_guard<std::mutex> lk(g_ui_cmd.m);
                        p_arr = g_ui_cmd.p_tgt;
                    }
                    for (int i = 0; i < 6; ++i)
                        p_delta[i] = p_arr[i];
                    // TOOL local increment request: XYZ in meters, RX/RY/RZ in radians.
                    const double trans_req = p_delta.head<3>().norm();
                    const double rot_req = p_delta.tail<3>().norm();
                    if ((trans_req > hmi_tool_delta_max_m + 1e-9) ||
                        (rot_req > hmi_tool_delta_max_rad + 1e-9))
                    {
                        std::cout << "[main:case 103] reject tool_delta_over_limit"
                                  << " trans_req=" << trans_req
                                  << " rot_req=" << rot_req
                                  << " limit_trans_m=" << hmi_tool_delta_max_m
                                  << " limit_rot_rad=" << hmi_tool_delta_max_rad
                                  << "\n";
                        begin_motion_tracking(mode, false, std::chrono::milliseconds(300));
                        std::lock_guard<std::mutex> lk(g_ui_st.m);
                        g_ui_st.last_errno = -2204;
                        break;
                    }
                    if (trans_req < hmi_tool_delta_deadband_m &&
                        rot_req < hmi_tool_delta_deadband_rad)
                    {
                        std::cout << "[main:case 103] ignore tool_delta_deadband"
                                  << " trans_req=" << trans_req
                                  << " rot_req=" << rot_req
                                  << " deadband_m=" << hmi_tool_delta_deadband_m
                                  << " deadband_rad=" << hmi_tool_delta_deadband_rad
                                  << "\n";
                        last_mode = mode;
                        begin_motion_tracking(mode, true, std::chrono::milliseconds(120));
                        std::lock_guard<std::mutex> lk(g_ui_st.m);
                        g_ui_st.last_errno = 0;
                        g_ui_st.last_hmi_plc_case = mode;
                        break;
                    }
                }
                else
                {
                    p_delta(0) = -std::min(0.05, kMaxSafeTestTranslationM);
                }

                std::cout << "[main:case 103] q_hw=" << q_current.transpose() << "\n";
                std::cout << "[main:case 103] pose_now=" << pose.transpose() << "\n";
                std::cout << "[main:case 103] tool_delta=" << p_delta.transpose() << "\n";

                int speed_pct_state = hmi_speed_pct_cached;
                {
                    std::lock_guard<std::mutex> lk(g_ui_st.m);
                    if (g_ui_st.speed_pct >= 10 && g_ui_st.speed_pct <= 100)
                        speed_pct_state = g_ui_st.speed_pct;
                }
                std::cout << "[main:case 103] speed_ctx speed_pct_state=" << speed_pct_state
                          << " speed_scale_state="
                          << std::clamp(static_cast<double>(speed_pct_state) / 100.0,
                                        static_cast<double>(kSpeedPctHardMin) / 100.0, 1.00)
                          << " src=" << ((src == ControlSource::HMI) ? "HMI" : "PLC")
                          << " planner_chain_rev=tool_local_delta_v1"
                          << "\n";
                const double trans_req_total = p_delta.head<3>().norm();
                const double rot_req_total = p_delta.tail<3>().norm();

                const Eigen::Matrix4d T_now = PoseVecToMatrix(pose);
                const Eigen::Matrix4d T_delta_local = PoseVecToMatrix(p_delta);
                const Eigen::Matrix4d T_target = T_now * T_delta_local;
                Eigen::VectorXd pose_target_req = MatrixToPoseVec(T_target);
                if (pose_target_req.size() != 6 || !pose_target_req.allFinite())
                {
                    std::cerr << "[main:case 103] pose compose failed, skip enqueue.\n";
                    begin_motion_tracking(mode, false, std::chrono::milliseconds(300));
                    if (src == ControlSource::HMI)
                    {
                        std::lock_guard<std::mutex> lk(g_ui_st.m);
                        g_ui_st.last_errno = -2202;
                    }
                    break;
                }

                Eigen::VectorXd q_goal_hw = q_current;
                double planned_total_s = 0.0;
                std::string fail_reason;
                bool enqueue_ok = try_enqueue_movel_preplanned_common(q_current,
                                                                      pose,
                                                                      pose_target_req,
                                                                      "case103_tool_local_delta_MoveL",
                                                                      false,
                                                                      &q_goal_hw,
                                                                      &planned_total_s,
                                                                      &fail_reason);
                if (!enqueue_ok && fail_reason.empty())
                {
                    fail_reason = "tool_local_delta_plan_failed";
                }
                std::string planned_path = enqueue_ok
                                               ? "case103_tool_local_delta_MoveL"
                                               : "none";

                const bool pure_rotation_like =
                    (trans_req_total <= case103_rot_fallback_trans_eps_m + 1e-12) &&
                    (rot_req_total > hmi_tool_delta_deadband_rad + 1e-12);
                if (!enqueue_ok && pure_rotation_like)
                {
                    std::cout << "[main:case 103] fallback_try=ik_movej"
                              << " trans_req=" << trans_req_total
                              << " rot_req=" << rot_req_total
                              << " trans_eps=" << case103_rot_fallback_trans_eps_m
                              << " fail_reason=" << fail_reason
                              << "\n";
                    const pinocchio::SE3 target_tcp(T_target.block<3, 3>(0, 0), T_target.block<3, 1>(0, 3));
                    RobotArm::PlanReport ik_rep;
                    Eigen::VectorXd q_goal_try_hw;
                    const bool ik_ok =
                        ctx.arm->Debug_SolveIK_TcpSE3(q_current, target_tcp, &q_goal_try_hw, &ik_rep);
                    PrintPlanReport("case103_tool_local_delta_IK", ik_rep);
                    if (ik_ok && q_goal_try_hw.size() == 6 && q_goal_try_hw.allFinite())
                    {
                        const double dq_inf = (q_goal_try_hw - q_current).cwiseAbs().maxCoeff();
                        if (std::isfinite(dq_inf) && dq_inf <= case103_rot_fallback_max_dq_rad + 1e-9)
                        {
                            bool used_segmented = false;
                            double movej_planned_s = 0.0;
                            std::string movej_reason;
                            const bool movej_ok = try_enqueue_movej_preplanned(q_current,
                                                                                q_goal_try_hw,
                                                                                "case103_tool_local_delta_IKFallback",
                                                                                &used_segmented,
                                                                                &movej_planned_s,
                                                                                &movej_reason);
                            if (movej_ok)
                            {
                                enqueue_ok = true;
                                q_goal_hw = q_goal_try_hw;
                                planned_total_s = movej_planned_s;
                                planned_path = used_segmented
                                                   ? "case103_tool_local_delta_IKFallback_MoveJSeq"
                                                   : "case103_tool_local_delta_IKFallback_MoveJ";
                                fail_reason = "fallback=ik_movej";
                            }
                            else
                            {
                                std::ostringstream oss;
                                oss << "movel_fail={" << fail_reason << "}; ik_movej_fail={"
                                    << (movej_reason.empty() ? "enqueue_failed" : movej_reason) << "}";
                                fail_reason = oss.str();
                            }
                        }
                        else
                        {
                            std::ostringstream oss;
                            oss << "movel_fail={" << fail_reason << "}; ik_dq_inf_exceed="
                                << dq_inf << " limit=" << case103_rot_fallback_max_dq_rad;
                            fail_reason = oss.str();
                        }
                    }
                    else
                    {
                        std::ostringstream oss;
                        oss << "movel_fail={" << fail_reason << "}; ik_fail={"
                            << (ik_rep.reason.empty() ? "solve_failed" : ik_rep.reason) << "}";
                        fail_reason = oss.str();
                    }
                }

                p_Target = pose_target_req;
                std::cout << "[main:case 103] enqueue_ok=" << enqueue_ok
                          << " path=" << planned_path
                          << " pose_target_req=" << pose_target_req.transpose()
                          << " q_goal_hw=" << q_goal_hw.transpose()
                          << " plan_total_s=" << planned_total_s
                          << " preplanned=" << (enqueue_ok ? 1 : 0)
                          << " reason=" << fail_reason
                          << " motion_active_now=" << ctx.arm->Is_Motion_Active()
                          << std::endl;

                last_mode = mode;
                const auto timeout_case103 =
                    (planned_total_s > 0.0)
                        ? timeout_from_plan_total_s(planned_total_s, 8.0, 120.0)
                        : estimate_timeout_from_joint_delta(q_current, q_goal_hw);
                const bool has_goal_hw =
                    (q_goal_hw.size() == 6 && q_goal_hw.allFinite());
                if (enqueue_ok && has_goal_hw)
                    begin_motion_tracking(mode, enqueue_ok, timeout_case103, &q_goal_hw, 0.04);
                else
                    begin_motion_tracking(mode, enqueue_ok, timeout_case103);
                if (src == ControlSource::HMI)
                {
                    std::lock_guard<std::mutex> lk(g_ui_st.m);
                    g_ui_st.last_errno = enqueue_ok ? 0 : -2202;
                }
                break;
            }
            case 10010:
            {
                q_current = ec.Get_Joint_Angle();
                if (q_current.size() != 6 || !q_current.allFinite())
                {
                    std::cerr << "[main:case 10010] invalid q feedback, skip enqueue.\n";
                    begin_motion_tracking(mode, false, std::chrono::seconds(1));
                    break;
                }
                const bool busy_case10010 = ctx.arm->Is_Motion_Active() || ctx.arm->Has_Pending_Motion();
                if (busy_case10010)
                {
                    std::cout << "[main:case 10010] busy_hard_reject active="
                              << (ctx.arm->Is_Motion_Active() ? 1 : 0)
                              << " pending=" << (ctx.arm->Has_Pending_Motion() ? 1 : 0)
                              << "\n";
                    begin_motion_tracking(mode, false, std::chrono::milliseconds(120));
                    if (src == ControlSource::HMI)
                    {
                        std::lock_guard<std::mutex> lk(g_ui_st.m);
                        g_ui_st.last_errno = -2205;
                    }
                    break;
                }

                ctx.arm->SyncToFeedbackIdle(q_current, false);
                if (!try_compute_tool_pose(q_current, &pose, "case10010_pose_now"))
                {
                    std::cerr << "[main:case 10010] fk_failed, skip enqueue.\n";
                    begin_motion_tracking(mode, false, std::chrono::milliseconds(300));
                    if (src == ControlSource::HMI)
                    {
                        std::lock_guard<std::mutex> lk(g_ui_st.m);
                        g_ui_st.last_errno = -2202;
                    }
                    break;
                }

                if (!vision_camera || !vision_detector)
                {
                    try
                    {
                        vision_camera = std::make_unique<LuminWaveD3CRGBD>();
                        vision_detector = std::make_unique<OnnxRuntimeYOLO>(
                            ONNXRUNTIME_MODEL_DIR,
                            std::vector<std::string>{"circle"},
                            0.1,
                            0.1,
                            false);
                    }
                    catch (const std::exception& e)
                    {
                        std::cerr << "[main:case 10010] vision init exception: " << e.what() << "\n";
                        vision_camera.reset();
                        vision_detector.reset();
                    }
                    catch (...)
                    {
                        std::cerr << "[main:case 10010] vision init unknown exception\n";
                        vision_camera.reset();
                        vision_detector.reset();
                    }
                }

                // Each case10010 call should start from fresh perception state to avoid stale pose/ROI reuse.
                vision_state = VisionRuntimeState{};
                bool final_round_ok = false;
                bool any_round_ok = false;
                std::string final_round_reason = "vision_not_ready";
                Eigen::VectorXd object_pose_tool = Eigen::VectorXd::Zero(6);
                int success_rounds = 0;
                int last_success_round = -1;
                for (int recog_round = 0; recog_round < case10010_recognize_times; ++recog_round)
                {
                    bool round_ok = false;
                    std::string round_reason = "vision_not_ready";
                    Eigen::VectorXd round_pose_tool = Eigen::VectorXd::Zero(6);
                    const auto vision_deadline =
                        std::chrono::steady_clock::now() + std::chrono::milliseconds(case10010_vision_wait_ms);
                    while (std::chrono::steady_clock::now() < vision_deadline && !g_stop_requested.load())
                    {
                        if (vision_camera && vision_detector &&
                            TrySolveVisionPoseOnce(vision_camera.get(),
                                                   vision_detector.get(),
                                                   shape_recognition.get(),
                                                   vision_intrinsic,
                                                   vision_extrinsic_runtime,
                                                   &vision_state,
                                                   &round_pose_tool,
                                                   &round_reason))
                        {
                            round_ok = true;
                            break;
                        }
                        std::this_thread::sleep_for(std::chrono::milliseconds(20));
                    }

                    final_round_ok = round_ok &&
                                     round_pose_tool.size() == 6 &&
                                     round_pose_tool.allFinite();
                    const bool current_round_ok = final_round_ok;
                    final_round_reason = round_reason;
                    if (current_round_ok)
                    {
                        any_round_ok = true;
                        ++success_rounds;
                        last_success_round = recog_round + 1;
                        object_pose_tool = round_pose_tool;
                        recognise_pose_cache = round_pose_tool;
                        Vision_Result_pose = round_pose_tool;
                        recognise_pose_valid = true;
                        Eigen::Matrix<double, 6, 1> pose6 = round_pose_tool.head<6>();
                        g_recognise_pose_pub.publish(pose6);
                        std::cout << "[main:case 10010] recognize_round="
                                  << (recog_round + 1) << "/" << case10010_recognize_times
                                  << " ok=1 pose_tool=" << round_pose_tool.transpose() << "\n";
                    }
                    else
                    {
                        std::cout << "[main:case 10010] recognize_round="
                                  << (recog_round + 1) << "/" << case10010_recognize_times
                                  << " ok=0 reason="
                                  << (round_reason.empty() ? "no_valid_pose" : round_reason) << "\n";
                    }
                }

                const bool pose_ready =
                    case10010_require_final_round_ok ? final_round_ok : any_round_ok;
                if (!pose_ready || object_pose_tool.size() != 6 || !object_pose_tool.allFinite())
                {
                    std::cerr << "[main:case 10010] vision_failed reason="
                              << (final_round_reason.empty() ? "no_valid_pose" : final_round_reason)
                              << " rounds=" << case10010_recognize_times
                              << " success_rounds=" << success_rounds
                              << " policy=" << (case10010_require_final_round_ok ? "final_round" : "any_round")
                              << " wait_ms=" << case10010_vision_wait_ms << "\n";
                    std::cout << "[main:auto_chain] case10010 vision_failed -> 0\n";
                    chained_case_override = 0;
                    last_mode = -1;
                    begin_motion_tracking(mode, false, std::chrono::milliseconds(300));
                    {
                        std::lock_guard<std::mutex> lk(g_ui_st.m);
                        g_ui_st.last_hmi_plc_case = 0;
                        g_ui_st.last_errno = -2210;
                    }
                    break;
                }
                std::cout << "[main:case 10010] selected_pose_round=" << last_success_round
                          << " success_rounds=" << success_rounds
                          << " policy=" << (case10010_require_final_round_ok ? "final_round" : "any_round")
                          << "\n";

                const Eigen::Matrix4d T_now = PoseVecToMatrix(pose);
                const Eigen::Matrix4d T_object_tool = PoseVecToMatrix(object_pose_tool);
                const Eigen::Matrix4d T_object_base = T_now * T_object_tool;
                Eigen::Vector3d depth_dir_base = T_object_base.block<3, 1>(0, 2);
                if (!depth_dir_base.allFinite() || depth_dir_base.norm() < 1e-9)
                {
                    std::cerr << "[main:case 10010] invalid depth_dir_base from object pose\n";
                    begin_motion_tracking(mode, false, std::chrono::milliseconds(300));
                    if (src == ControlSource::HMI)
                    {
                        std::lock_guard<std::mutex> lk(g_ui_st.m);
                        g_ui_st.last_errno = -2202;
                    }
                    break;
                }
                depth_dir_base.normalize();
                Eigen::Matrix4d T_target = Eigen::Matrix4d::Identity();
                T_target.block<3, 3>(0, 0) = T_object_base.block<3, 3>(0, 0);
                T_target.block<3, 1>(0, 3) =
                    T_object_base.block<3, 1>(0, 3) +
                    (case10010_depth_sign * case10010_depth_distance_m) * depth_dir_base;
                const Eigen::VectorXd pose_target_req = MatrixToPoseVec(T_target);
                if (pose_target_req.size() != 6 || !pose_target_req.allFinite())
                {
                    std::cerr << "[main:case 10010] compose_target_failed\n";
                    begin_motion_tracking(mode, false, std::chrono::milliseconds(300));
                    if (src == ControlSource::HMI)
                    {
                        std::lock_guard<std::mutex> lk(g_ui_st.m);
                        g_ui_st.last_errno = -2202;
                    }
                    break;
                }

                Eigen::VectorXd q_goal_hw = q_current;
                double planned_total_s = 0.0;
                std::string fail_reason;
                const bool enqueue_ok = try_enqueue_movel_preplanned_common(q_current,
                                                                            pose,
                                                                            pose_target_req,
                                                                            "case10010_vision_above_MoveL",
                                                                            false,
                                                                            &q_goal_hw,
                                                                            &planned_total_s,
                                                                            &fail_reason);
                if (!enqueue_ok && fail_reason.empty())
                    fail_reason = "case10010_plan_failed";

                p_Target = pose_target_req;
                std::cout << "[main:case 10010] vision_pose_tool=" << object_pose_tool.transpose()
                          << " recog_rounds=" << case10010_recognize_times
                          << " depth_distance_m=" << case10010_depth_distance_m
                          << " depth_sign=" << case10010_depth_sign
                          << " pose_target_req=" << pose_target_req.transpose()
                          << " enqueue_ok=" << enqueue_ok
                          << " plan_total_s=" << planned_total_s
                          << " reason=" << fail_reason
                          << "\n";

                last_mode = mode;
                const auto timeout_case10010 =
                    (planned_total_s > 0.0)
                        ? timeout_from_plan_total_s(planned_total_s, 8.0, 120.0)
                        : estimate_timeout_from_joint_delta(q_current, q_goal_hw);
                const bool has_goal_hw = (q_goal_hw.size() == 6 && q_goal_hw.allFinite());
                if (enqueue_ok && has_goal_hw)
                    begin_motion_tracking(mode, enqueue_ok, timeout_case10010, &q_goal_hw, 0.04);
                else
                    begin_motion_tracking(mode, enqueue_ok, timeout_case10010);
                if (src == ControlSource::HMI)
                {
                    std::lock_guard<std::mutex> lk(g_ui_st.m);
                    g_ui_st.last_errno = enqueue_ok ? 0 : -2202;
                }
                break;
            }
            case 10020:
            {
                q_current = ec.Get_Joint_Angle();
                if (q_current.size() != 6 || !q_current.allFinite())
                {
                    std::cerr << "[main:case 10020] invalid q feedback, skip enqueue.\n";
                    begin_motion_tracking(mode, false, std::chrono::seconds(1));
                    break;
                }
                const bool busy_case10020 = ctx.arm->Is_Motion_Active() || ctx.arm->Has_Pending_Motion();
                if (busy_case10020)
                {
                    std::cout << "[main:case 10020] busy_hard_reject active="
                              << (ctx.arm->Is_Motion_Active() ? 1 : 0)
                              << " pending=" << (ctx.arm->Has_Pending_Motion() ? 1 : 0)
                              << "\n";
                    begin_motion_tracking(mode, false, std::chrono::milliseconds(120));
                    if (src == ControlSource::HMI)
                    {
                        std::lock_guard<std::mutex> lk(g_ui_st.m);
                        g_ui_st.last_errno = -2205;
                    }
                    break;
                }

                ctx.arm->SyncToFeedbackIdle(q_current, false);
                if (!try_compute_tool_pose(q_current, &pose, "case10020_pose_now"))
                {
                    std::cerr << "[main:case 10020] fk_failed, skip enqueue.\n";
                    begin_motion_tracking(mode, false, std::chrono::milliseconds(300));
                    if (src == ControlSource::HMI)
                    {
                        std::lock_guard<std::mutex> lk(g_ui_st.m);
                        g_ui_st.last_errno = -2202;
                    }
                    break;
                }

                Eigen::VectorXd pose_target_req = pose;
                pose_target_req(0) += case10020_dx_base_m;
                if (pose_target_req.size() != 6 || !pose_target_req.allFinite())
                {
                    std::cerr << "[main:case 10020] compose_target_failed\n";
                    begin_motion_tracking(mode, false, std::chrono::milliseconds(300));
                    if (src == ControlSource::HMI)
                    {
                        std::lock_guard<std::mutex> lk(g_ui_st.m);
                        g_ui_st.last_errno = -2202;
                    }
                    break;
                }

                Eigen::VectorXd q_goal_hw = q_current;
                double planned_total_s = 0.0;
                std::string fail_reason;
                const bool enqueue_ok = try_enqueue_movel_preplanned_common(q_current,
                                                                            pose,
                                                                            pose_target_req,
                                                                            "case10020_base_dx_MoveL",
                                                                            false,
                                                                            &q_goal_hw,
                                                                            &planned_total_s,
                                                                            &fail_reason);
                if (!enqueue_ok && fail_reason.empty())
                    fail_reason = "case10020_plan_failed";

                p_Target = pose_target_req;
                std::cout << "[main:case 10020] pose_now=" << pose.transpose()
                          << " dx_base_m=" << case10020_dx_base_m
                          << " pose_target_req=" << pose_target_req.transpose()
                          << " enqueue_ok=" << enqueue_ok
                          << " plan_total_s=" << planned_total_s
                          << " reason=" << fail_reason
                          << "\n";

                last_mode = mode;
                const auto timeout_case10020 =
                    (planned_total_s > 0.0)
                        ? timeout_from_plan_total_s(planned_total_s, 8.0, 120.0)
                        : estimate_timeout_from_joint_delta(q_current, q_goal_hw);
                const bool has_goal_hw = (q_goal_hw.size() == 6 && q_goal_hw.allFinite());
                if (enqueue_ok && has_goal_hw)
                    begin_motion_tracking(mode, enqueue_ok, timeout_case10020, &q_goal_hw, 0.04);
                else
                    begin_motion_tracking(mode, enqueue_ok, timeout_case10020);
                if (src == ControlSource::HMI)
                {
                    std::lock_guard<std::mutex> lk(g_ui_st.m);
                    g_ui_st.last_errno = enqueue_ok ? 0 : -2202;
                }
                break;
            }
            case 10030:
            {
                q_current = ec.Get_Joint_Angle();
                if (q_current.size() != 6 || !q_current.allFinite())
                {
                    std::cerr << "[main:case 10030] invalid q feedback, skip enqueue.\n";
                    begin_motion_tracking(mode, false, std::chrono::seconds(1));
                    break;
                }
                const bool busy_case10030 = ctx.arm->Is_Motion_Active() || ctx.arm->Has_Pending_Motion();
                if (busy_case10030)
                {
                    std::cout << "[main:case 10030] busy_hard_reject active="
                              << (ctx.arm->Is_Motion_Active() ? 1 : 0)
                              << " pending=" << (ctx.arm->Has_Pending_Motion() ? 1 : 0)
                              << "\n";
                    begin_motion_tracking(mode, false, std::chrono::milliseconds(120));
                    if (src == ControlSource::HMI)
                    {
                        std::lock_guard<std::mutex> lk(g_ui_st.m);
                        g_ui_st.last_errno = -2205;
                    }
                    break;
                }

                ctx.arm->SyncToFeedbackIdle(q_current, false);
                if (!try_compute_tool_pose(q_current, &pose, "case10030_pose_now"))
                {
                    std::cerr << "[main:case 10030] fk_failed, skip enqueue.\n";
                    begin_motion_tracking(mode, false, std::chrono::milliseconds(300));
                    if (src == ControlSource::HMI)
                    {
                        std::lock_guard<std::mutex> lk(g_ui_st.m);
                        g_ui_st.last_errno = -2202;
                    }
                    break;
                }

                const Eigen::VectorXd pose_target_req = case10030_target_pose;
                if (pose_target_req.size() != 6 || !pose_target_req.allFinite())
                {
                    std::cerr << "[main:case 10030] target_pose_invalid\n";
                    begin_motion_tracking(mode, false, std::chrono::milliseconds(300));
                    if (src == ControlSource::HMI)
                    {
                        std::lock_guard<std::mutex> lk(g_ui_st.m);
                        g_ui_st.last_errno = -2202;
                    }
                    break;
                }

                Eigen::VectorXd q_goal_hw = q_current;
                double planned_total_s = 0.0;
                std::string fail_reason;
                const bool enqueue_ok = try_enqueue_movel_preplanned_common(q_current,
                                                                            pose,
                                                                            pose_target_req,
                                                                            "case10030_abs_pose_MoveL",
                                                                            false,
                                                                            &q_goal_hw,
                                                                            &planned_total_s,
                                                                            &fail_reason);
                if (!enqueue_ok && fail_reason.empty())
                    fail_reason = "case10030_plan_failed";

                p_Target = pose_target_req;
                std::cout << "[main:case 10030] pose_now=" << pose.transpose()
                          << " pose_target_req=" << pose_target_req.transpose()
                          << " enqueue_ok=" << enqueue_ok
                          << " plan_total_s=" << planned_total_s
                          << " reason=" << fail_reason
                          << "\n";

                last_mode = mode;
                const auto timeout_case10030 =
                    (planned_total_s > 0.0)
                        ? timeout_from_plan_total_s(planned_total_s, 8.0, 120.0)
                        : estimate_timeout_from_joint_delta(q_current, q_goal_hw);
                const bool has_goal_hw = (q_goal_hw.size() == 6 && q_goal_hw.allFinite());
                if (enqueue_ok && has_goal_hw)
                    begin_motion_tracking(mode, enqueue_ok, timeout_case10030, &q_goal_hw, 0.04);
                else
                    begin_motion_tracking(mode, enqueue_ok, timeout_case10030);
                if (src == ControlSource::HMI)
                {
                    std::lock_guard<std::mutex> lk(g_ui_st.m);
                    g_ui_st.last_errno = enqueue_ok ? 0 : -2202;
                }
                break;
            }
            case 300:
            { // 真机 EtherCAT 小步 MoveL 测试
                ctx.arm->Stop_Motion();

                q_current = ec.Get_Joint_Angle();
                if (q_current.size() != 6 || !q_current.allFinite())
                {
                    std::cerr << "[main:case 300] invalid q feedback, skip.\n";
                    begin_motion_tracking(mode, false, std::chrono::seconds(1));
                    break;
                }
                ctx.arm->SyncToFeedbackIdle(q_current, true);
                (void)try_compute_tool_pose(q_current, &pose, "case300_pose");

                std::cout << "[main:case 300] q_meas=" << q_current.transpose() << "\n";
                std::cout << "[main:case 300] pose_now=" << pose.transpose() << "\n";

                const std::array<double, 3> test_dx_m{{0.010, 0.020, 0.030}};
                bool enqueue_ok = false;
                double chosen_dx_m = 0.01;
                for (double dx_m : test_dx_m) {
                    if (std::abs(dx_m) > kMaxSafeTestTranslationM) {
                        continue;
                    }
                    p_Target = pose;
                    p_Target(0) -= dx_m;

                    RobotArm::PlanReport rep;
                    const bool plan_ok = ctx.arm->SelfTest_MoveL_IndustrialFast(q_current, p_Target, nullptr, &rep);
                    std::cout << "[main:case 300] probe_dx_m=" << dx_m
                              << " pose_target=" << p_Target.transpose() << "\n";
                    PrintPlanReport("case300_MoveL", rep);
                    if (!plan_ok) {
                        continue;
                    }

                    enqueue_ok = ctx.arm->Enqueue_Cartesian_Line_IndustrialFast(p_Target);
                    chosen_dx_m = dx_m;
                    break;
                }

                std::cout << "[main:case 300] Enqueue_Cartesian_Line ok=" << enqueue_ok
                          << " chosen_dx_m=" << chosen_dx_m
                          << " motion_active_now=" << ctx.arm->Is_Motion_Active()
                          << std::endl;

                last_mode = mode;
                begin_motion_tracking(mode, enqueue_ok, std::chrono::seconds(20));
                break;
            }
            case 400:
            {
                q_current = ec.Get_Joint_Angle();
                if (q_current.size() != 6 || !q_current.allFinite())
                {
                    std::cerr << "[main:case 400] invalid q feedback, skip.\n";
                    begin_motion_tracking(mode, false, std::chrono::seconds(1));
                    break;
                }
                const bool busy_case400 = ctx.arm->Is_Motion_Active() || ctx.arm->Has_Pending_Motion();
                if (busy_case400)
                {
                    std::cout << "[main:case 400] busy_hard_reject active="
                              << (ctx.arm->Is_Motion_Active() ? 1 : 0)
                              << " pending=" << (ctx.arm->Has_Pending_Motion() ? 1 : 0)
                              << "\n";
                    begin_motion_tracking(mode, false, std::chrono::milliseconds(120));
                    {
                        std::lock_guard<std::mutex> lk(g_ui_st.m);
                        g_ui_st.last_errno = -2205;
                    }
                    break;
                }
                ctx.arm->SyncToFeedbackIdle(q_current, false);
                if (!try_compute_tool_pose(q_current, &pose, "case400_pose"))
                {
                    std::cerr << "[main:case 400] fk failed at start.\n";
                    begin_motion_tracking(mode, false, std::chrono::seconds(1));
                    {
                        std::lock_guard<std::mutex> lk(g_ui_st.m);
                        g_ui_st.last_errno = -4013;
                    }
                    break;
                }

                if (handeye_calib.active)
                {
                    handeye_calib.manual_mode = true;
                    handeye_calib.manual_capture_pending = true;
                    std::cout << "[main:case 400] manual capture queued accepted="
                              << handeye_calib.accepted_samples << "/" << kHandEyeRequiredSamples
                              << " attempts=" << handeye_calib.total_capture_attempts << "\n";
                    publish_hmi_notice(
                        "case400 拍照请求已接收，正在采样...");
                    {
                        std::lock_guard<std::mutex> lk(g_ui_st.m);
                        g_ui_st.last_errno = 0;
                    }
                    last_mode = mode;
                    break;
                }

                reset_handeye_calibration();
                handeye_calib.active = true;
                handeye_calib.manual_mode = true;
                handeye_calib.manual_capture_pending = true;
                g_handeye_active.store(true, std::memory_order_relaxed);
                handeye_calib.phase = HandEyeCalibrationState::Phase::CaptureSample;
                hmi_preview_camera.reset();
                handeye_calib.out_dir = std::filesystem::path("handeye_calibration/data") / MakeTimestampedStem("case400_manual_dataset");

                auto fail_case400_init = [&](const std::string& reason, int err_code) {
                    handeye_calib.fail_reason = reason;
                    handeye_calib.phase = HandEyeCalibrationState::Phase::Failed;
                    handeye_calib.active = false;
                    g_handeye_active.store(false, std::memory_order_relaxed);
                    if (handeye_calib.camera)
                    {
                        try { handeye_calib.camera->StopStream(); } catch (...) {}
                        handeye_calib.camera.reset();
                    }
                    std::cerr << "[main:case 400] init failed: " << reason << "\n";
                    publish_hmi_notice("case400 FAIL: " + CompactHandEyeReasonForHmi(reason));
                    std::lock_guard<std::mutex> lk(g_ui_st.m);
                    g_ui_st.last_errno = err_code;
                };

                std::error_code ec_fs;
                std::filesystem::create_directories(handeye_calib.out_dir, ec_fs);
                std::filesystem::create_directories(handeye_calib.out_dir / "rgb", ec_fs);
                std::filesystem::create_directories(handeye_calib.out_dir / "depth", ec_fs);
                std::filesystem::create_directories(handeye_calib.out_dir / "pose", ec_fs);
                if (ec_fs)
                {
                    fail_case400_init("failed to create output directories", -4006);
                    last_mode = mode;
                    break;
                }

                try
                {
                    handeye_calib.camera = std::make_unique<LuminWaveD3CRGBD>();
                    handeye_calib.camera->StartStream();
                }
                catch (const std::exception& e)
                {
                    fail_case400_init(std::string("TOF camera init exception: ") + e.what(), -4007);
                    last_mode = mode;
                    break;
                }
                catch (...)
                {
                    fail_case400_init("TOF camera init unknown exception", -4007);
                    last_mode = mode;
                    break;
                }

                handeye_calib.dictionary = cv::aruco::getPredefinedDictionary(cv::aruco::DICT_4X4_50);
                handeye_calib.board_squares_x = std::clamp(
                    getenv_int_main("HAND_EYE_BOARD_SQUARES_X", kHandEyeBoardSquaresXDefault), 3, 20);
                handeye_calib.board_squares_y = std::clamp(
                    getenv_int_main("HAND_EYE_BOARD_SQUARES_Y", kHandEyeBoardSquaresYDefault), 3, 20);
                // Fixed physical board: black square side length = 47 mm.
                handeye_calib.board_square_size_m = kHandEyeBoardSquareSizeMDefault;
                handeye_calib.board_marker_size_m =
                    handeye_calib.board_square_size_m * kHandEyeBoardMarkerToSquareRatioDefault;

                handeye_calib.board = cv::aruco::CharucoBoard::create(
                    handeye_calib.board_squares_x,
                    handeye_calib.board_squares_y,
                    static_cast<float>(handeye_calib.board_square_size_m),
                    static_cast<float>(handeye_calib.board_marker_size_m),
                    handeye_calib.dictionary);
                if (!handeye_calib.dictionary || !handeye_calib.board)
                {
                    fail_case400_init("failed to create charuco board", -4009);
                    last_mode = mode;
                    break;
                }
                SaveHandEyeBoardTemplate(handeye_calib.out_dir, handeye_calib.board);
                handeye_calib.targets.clear();
                handeye_calib.target_reject_streak.clear();
                handeye_calib.samples.clear();
                handeye_calib.next_target_idx = 0;
                handeye_calib.accepted_samples = 0;
                handeye_calib.active_target_idx = -1;
                handeye_calib.q_center_hw = q_current;
                handeye_calib.pose_center = pose;
                handeye_calib.joint_delta_limit_rad = HandEyeJointDeltaLimitsRad();
                handeye_calib.total_capture_attempts = 0;
                handeye_calib.capture_retry_same_pose = 0;
                handeye_calib.max_capture_attempts = std::clamp(
                    EnvIntOrDefault("HAND_EYE_MAX_CAPTURE_ATTEMPTS", 800),
                    kHandEyeRequiredSamples,
                    5000);
                handeye_calib.max_capture_retry_same_pose = 0;
                handeye_calib.max_accepted_samples = std::max(kHandEyeRequiredSamples, 120);
                handeye_calib.require_more_samples_after_quality_fail = false;
                handeye_calib.finalize_quality_retry_count = 0;
                handeye_calib.settle_ok_consec = 0;
                handeye_calib.phase_deadline = std::chrono::steady_clock::now();
                g_rtlog_enable.store(false, std::memory_order_relaxed);

                std::string manifest_error;
                (void)WriteHandEyeManifestCsv(handeye_calib, &manifest_error, 0);

                std::cout << "[main:case 400] output_dir=" << handeye_calib.out_dir
                          << " mode=manual_capture"
                          << " required_samples=" << kHandEyeRequiredSamples
                          << " camera=TOF(LuminWave D3C)"
                          << " sdk=include/sensor/camera/luminwave"
                          << " board=" << handeye_calib.board_squares_x << "x" << handeye_calib.board_squares_y
                          << " square_mm=" << (handeye_calib.board_square_size_m * 1000.0)
                          << " marker_mm=" << (handeye_calib.board_marker_size_m * 1000.0)
                          << " rgb_dir=" << (handeye_calib.out_dir / "rgb")
                          << " depth_dir=" << (handeye_calib.out_dir / "depth")
                          << " pose_dir=" << (handeye_calib.out_dir / "pose")
                          << " manifest=" << (handeye_calib.out_dir / "manifest.csv")
                          << " max_capture_attempts=" << handeye_calib.max_capture_attempts
                          << "\n";
                const auto& quality_gate = GetHandEyeDetectionQualityGate();
                std::cout << "[main:case 400] detection_quality_gate"
                          << " marker>=" << quality_gate.min_markers
                          << " charuco>=" << quality_gate.min_charuco
                          << " rmse<=" << quality_gate.max_reproj_rmse_px
                          << " sharpness>=" << quality_gate.min_sharpness_lap_var
                          << " env=(HAND_EYE_QUALITY_MIN_MARKERS,"
                          << "HAND_EYE_QUALITY_MIN_CHARUCO,"
                          << "HAND_EYE_QUALITY_MAX_REPROJ_RMSE_PX,"
                          << "HAND_EYE_QUALITY_MIN_SHARPNESS_LAP_VAR)"
                          << "\n";
                const int capture_flush_frames = std::clamp(
                    EnvIntOrDefault("HAND_EYE_CAPTURE_FLUSH_FRAMES", 2), 0, 8);
                const int capture_flush_interval_ms = std::clamp(
                    EnvIntOrDefault("HAND_EYE_CAPTURE_FLUSH_INTERVAL_MS", 35), 0, 200);
                const HandEyeCaptureInputColorOrder capture_input_color_order =
                    GetHandEyeCaptureInputColorOrder();
                const double capture_sync_q_inf_tol_rad = std::clamp(
                    getenv_double_main("HAND_EYE_CAPTURE_SYNC_Q_INF_RAD", 0.003), 0.0001, 0.05);
                const double capture_sync_pos_tol_m = std::clamp(
                    getenv_double_main("HAND_EYE_CAPTURE_SYNC_POS_M", 0.0015), 0.0001, 0.05);
                const double capture_sync_rot_tol_rad = std::clamp(
                    getenv_double_main("HAND_EYE_CAPTURE_SYNC_ROT_RAD", 0.02), 0.0005, 0.50);
                std::cout << "[main:case 400] capture_sync_gate"
                          << " flush_frames=" << capture_flush_frames
                          << " flush_interval_ms=" << capture_flush_interval_ms
                          << " color_order=" << HandEyeCaptureInputColorOrderName(capture_input_color_order)
                          << " q_inf<=" << capture_sync_q_inf_tol_rad
                          << " dpos_m<=" << capture_sync_pos_tol_m
                          << " drot_rad<=" << capture_sync_rot_tol_rad
                          << "\n";
                std::cout << "[main:case 400][manual] profile=operator_capture"
                          << " required_samples=" << kHandEyeRequiredSamples
                          << " fixed_color_order=" << HandEyeCaptureInputColorOrderName(capture_input_color_order)
                          << "\n";
                const bool final_gate_enable = (EnvIntOrDefault("HAND_EYE_FINAL_GATE_ENABLE", 1) != 0);
                const double final_gate_max_t_mm = std::clamp(
                    EnvDoubleOrDefault("HAND_EYE_FINAL_MAX_TRANS_RMSE_MM", 8.0), 0.5, 2000.0);
                const double final_gate_max_r_deg = std::clamp(
                    EnvDoubleOrDefault("HAND_EYE_FINAL_MAX_ROT_RMSE_DEG", 1.0), 0.05, 180.0);
                const int final_gate_min_inliers = std::clamp(
                    EnvIntOrDefault("HAND_EYE_FINAL_MIN_INLIERS", kHandEyeRequiredSamples), 6, 2048);
                const double final_gate_max_outlier_ratio = std::clamp(
                    EnvDoubleOrDefault("HAND_EYE_FINAL_MAX_OUTLIER_RATIO", 0.35), 0.0, 0.99);
                std::cout << "[main:case 400] final_quality_gate"
                          << " enable=" << (final_gate_enable ? 1 : 0)
                          << " t_mm<=" << final_gate_max_t_mm
                          << " r_deg<=" << final_gate_max_r_deg
                          << " min_inliers=" << final_gate_min_inliers
                          << " max_outlier_ratio=" << final_gate_max_outlier_ratio
                          << "\n";
                {
                    cv::Mat rgb_probe;
                    cv::Mat depth_probe;
                    handeye_calib.camera->Get_Image(rgb_probe, depth_probe);
                    const auto intr = handeye_calib.camera->GetOutputIntrinsics();
                    std::cout << "[main:case 400] tof_intrinsics_valid=" << (intr.valid ? 1 : 0)
                              << " fx=" << intr.fx
                              << " fy=" << intr.fy
                              << " cx=" << intr.cx
                              << " cy=" << intr.cy
                              << " k1=" << intr.k1
                              << " k2=" << intr.k2
                              << " p1=" << intr.p1
                              << " p2=" << intr.p2
                              << " k3=" << intr.k3
                              << " frame_size=" << intr.width << "x" << intr.height
                              << " crop=(" << intr.crop.x << "," << intr.crop.y
                              << "," << intr.crop.width << "," << intr.crop.height << ")\n";
                }
                {
                    std::lock_guard<std::mutex> lk(g_ui_st.m);
                    g_ui_st.last_errno = 0;
                }
                publish_hmi_notice("case400 已启动：手动移动机器人后点击“视觉标定”拍照，当前 0/" +
                                   std::to_string(kHandEyeRequiredSamples) +
                                   "（本次已触发第1次拍照）");

                last_mode = mode;
                break;
            }
            case 90001:
            { // 测试用
                // ===== 上机小步安全验证 + RT CSV 记录 =====
                // 目的：把每周期下发的 q_cmd 与反馈 q_meas 记录到 CSV，用于诊断“抖动/突跳/回零”等问题。
                // 注意：本 case 仅负责入队与启动/停止日志；真正下发在 RT 控制线程 control_loop_rt() 中完成。

                Eigen::VectorXd q_meas = ec.Get_Joint_Angle();
                std::cout << "[case90001] q_meas=" << q_meas.transpose() << "\n";
                if (q_meas.size() != 6 || !q_meas.allFinite())
                {
                    std::cerr << "[case90001] invalid q feedback, skip.\n";
                    begin_motion_tracking(mode, false, std::chrono::seconds(1));
                    break;
                }

                // 先停止并对齐
                ctx.arm->Stop_Motion();
                ctx.arm->SyncToFeedbackIdle(q_meas, false);
                // Eigen::VectorXd dpose(6);
                // dpose << 0.1, 0, 0, 0.0, 0.0, 0.0;
                // arm.Enqueue_Cartesian_Line_ToolRelative(dpose);
                Eigen::VectorXd pose_target = Eigen::VectorXd::Zero(6);
                (void)try_compute_tool_pose(q_meas, &pose_target, "case90001_pose_target");
                pose_target(0) = pose_target(0) - 0.1;
                // std::vector<Eigen::VectorXd> wps;
                // wps.push_back(pose_target);  // 只放一个目标点即可（当前点会在函数内部自动加入）

                //  bool ok = arm.Enqueue_Cartesian_Path_CurveSmooth(wps);
                // ctx.arm->Enqueue_Cartesian_Line(pose_target);

                // 生成一个非常小的 MoveJ（默认只动 J1 +0.01rad，避免视觉“幅度大”）
                Eigen::VectorXd q_tgt = q_meas;

                //  q_tgt[3] += 0.1;
                //   q_tgt[0] -= 0.1;
                // q_tgt[3] += 2.5; // 0.01rad ≈ 0.57deg，先确认方向/换算完全正确再改大
                /*q_tgt[0] -= 0.3; // 0.01rad ≈ 0.57deg，先确认方向/换算完全正确再改大
                 q_tgt[1] -= 0.3; // 0.01rad ≈ 0.57deg，先确认方向/换算完全正确再改大
                  q_tgt[2] -= 0.3; // 0.01rad ≈ 0.57deg，先确认方向/换算完全正确再改大
                   q_tgt[3] -= 0.3; // 0.01rad ≈ 0.57deg，先确认方向/换算完全正确再改大
                    q_tgt[4] -= 0.3; // 0.01rad ≈ 0.57deg，先确认方向/换算完全正确再改大
                     q_tgt[5] -= 0.3; // 0.01rad ≈ 0.57deg，先确认方向/换算完全正确再改大*/
                // bool ok = ctx.arm->Enqueue_Joint_PTP(q_tgt);
                // std::cout << "[case90001] Enqueue MoveJ ok=" << ok
                //          << " q_tgt=" << q_tgt.transpose() << "\n";

                // 启动日志
                g_rtlog_n.store(0, std::memory_order_relaxed);
                g_rtlog_label = "case90001";
                g_rtlog_path = MakeTimestampedCsvName("rt_case90001");
                g_rtlog_enable.store(true, std::memory_order_relaxed);

                // 等待轨迹执行结束（带超时）；并额外记录 1s hold 段
                const double timeout_s = 12.0;
                const auto t0 = std::chrono::steady_clock::now();

                // 停止日志并落盘
                last_mode = mode;
                break;
            }

            case 20001: // 盖子从存储点取放起始点
            {
                // bool ok_enqueue = false;
                //  Eigen::VectorXd deltpose(6);
                //   deltpose<<0.005,0,0,0,0,0;
                // ok_enqueue=arm.Enqueue_Cartesian_Line_ToolRelative(deltpose);
                ok_enqueue = arm.Enqueue_Joint_PTP(ANGLE_CAP_START);

                std::cout << "Enqueue_Cartesian_Line ok=" << ok_enqueue
                          << " target_pose=" << POSE_CAP_START.transpose() << std::endl;
                cmd_runsts = ok_enqueue;

                last_mode = mode;
                completion_sent = false;
                break;
            }
            case 20003: // 盖子存储位存放终点
            {
                // bool ok_enqueue = false;

                ok_enqueue = arm.Enqueue_Joint_PTP(ANGLE_CAP_END);
                // arm.Enqueue_Joint_Sequence(q_start);
                std::cout << "Enqueue_Cartesian_Line ok=" << ok_enqueue
                          << " target_pose=" << ANGLE_CAP_END.transpose() << std::endl;
                /*if (ok_enqueue)
                {
                    // 若需要与PLC握手，可在这里写回“已接收/开始执行”
                    if (plc_worker.WriteRegisterAsync(1510, 20004) != 1)
                        OutPut_Error_Log("main: failed to write D1510=20004");
                }*/
                cmd_runsts = ok_enqueue;
                last_mode = mode;
                completion_sent = false;

                break;
            }
            case 20005: // 盖子存储位存放识别点
            {
                // bool ok_enqueue = false;

                Eigen::VectorXd deltpose(6);
                // deltpose<<0.3,0,0,0,0,0;
                // ok_enqueue=arm.Enqueue_Cartesian_Line_ToolRelative(deltpose);
                ok_enqueue = arm.Enqueue_Joint_PTP(ANGLE_CAP_READY);

                std::cout << "Enqueue_Cartesian_Line ok=" << ok_enqueue
                          << " target_pose=" << ANGLE_CAP_READY.transpose() << std::endl;
                /*if (ok_enqueue)
                {
                    // 若需要与PLC握手，可在这里写回“已接收/开始执行”
                    if (plc_worker.WriteRegisterAsync(1510, 20006) != 1)
                        OutPut_Error_Log("main: failed to write D1510=20004");
                }*/
                cmd_runsts = ok_enqueue;
                last_mode = mode;
                completion_sent = false;

                break;
            }
            case 20007: // 盖子装配识别点
            {
                // bool ok_enqueue = false;

                // Eigen::VectorXd deltpose(6);
                //  deltpose<<0,0,-0.6,0,0,0;
                // ok_enqueue=arm.Enqueue_Cartesian_Line_ToolRelative(deltpose);
                ok_enqueue = arm.Enqueue_Joint_PTP(ANGLE_CAPASSEMBLY_READY);

                std::cout << "Enqueue_Cartesian_Line ok=" << ok_enqueue
                          << " target_pose=" << ANGLE_CAPASSEMBLY_READY.transpose() << std::endl;
                /* if (ok_enqueue)
                 {
                     // 若需要与PLC握手，可在这里写回“已接收/开始执行”
                     if (plc_worker.WriteRegisterAsync(1510, 20008) != 1)
                         OutPut_Error_Log("main: failed to write D1510=20004");
                 }*/
                cmd_runsts = ok_enqueue;
                last_mode = mode;
                completion_sent = false;

                break;
            }
            case 20009: // 盖子装配起点
            {
                // bool ok_enqueue = false;

                // Eigen::VectorXd deltpose(6);
                //  deltpose<<0,-0.01,0,0,0,0;
                // ok_enqueue=arm.Enqueue_Cartesian_Line_ToolRelative(deltpose);
                ok_enqueue = arm.Enqueue_Joint_PTP(ANGLE_CAPASSEMBLY_START);

                std::cout << "Enqueue_Cartesian_Line ok=" << ok_enqueue
                          << " target_pose=" << ANGLE_CAPASSEMBLY_START.transpose() << std::endl;
                /*if (ok_enqueue)
                {
                    // 若需要与PLC握手，可在这里写回“已接收/开始执行”
                    if (plc_worker.WriteRegisterAsync(1510, 200010) != 1)
                        OutPut_Error_Log("main: failed to write D1510=20004");
                }*/
                last_mode = mode;
                cmd_runsts = ok_enqueue;

                completion_sent = false;
                break;
            }
            case 20011: // 盖子装配脱开终点
            {
                // bool ok_enqueue = false;

                // Eigen::VectorXd deltpose(6);
                // deltpose<<0,0,0,-deg2rad(0.5),0,0;
                // ok_enqueue=arm.Enqueue_Cartesian_Line_ToolRelative(deltpose);
                ok_enqueue = arm.Enqueue_Joint_PTP(ANGLE_CAPASSEMBLY_END);

                std::cout << "Enqueue_Cartesian_Line ok=" << ok_enqueue
                          << " target_pose=" << ANGLE_CAPASSEMBLY_END.transpose() << std::endl;
                /* if (ok_enqueue)
                 {
                     // 若需要与PLC握手，可在这里写回“已接收/开始执行”
                     if (plc_worker.WriteRegisterAsync(1510, 200012) != 1)
                         OutPut_Error_Log("main: failed to write D1510=20004");
                 }*/
                last_mode = mode;
                cmd_runsts = ok_enqueue;

                completion_sent = false;
                break;
            }

            case 30001: // 耦合器到识别点位姿识别
            {
                // bool ok_enqueue = false;

                // Eigen::VectorXd deltpose(6);
                // deltpose<<0,0,0,-deg2rad(0.5),0,0;
                // ok_enqueue=arm.Enqueue_Cartesian_Line_ToolRelative(deltpose);
                // ok_enqueue = arm.Enqueue_Joint_PTP(ANGLE_CONNECTOR_READY);

                std::cout << "Enqueue_Cartesian_Line ok=" << ok_enqueue
                          << " target_pose=" << ANGLE_CAPASSEMBLY_END.transpose() << std::endl;
                /*if (ok_enqueue)
                {
                    // 若需要与PLC握手，可在这里写回“已接收/开始执行”
                    if (plc_worker.WriteRegisterAsync(1510, 200012) != 1)
                        OutPut_Error_Log("main: failed to write D1510=20004");
                }*/
                cmd_runsts = ok_enqueue;
                last_mode = mode;

                break;
            }
            case 30003: // 进行识别
            {
                // 识别3次，求平均值
                if (VisionTestCounter < 2)
                {
                    std::cout << "visiontest counter" << VisionTestCounter << std::endl;
                    Eigen::VectorXd deltpose(6);
                    deltpose << 0, 0, -0.08, 0, 0, 0;
                    ok_enqueue = arm.Enqueue_Cartesian_Line_ToolRelative(deltpose);
                }

                if (VisionTestCounter < 3)
                {
                    oldcase = 30003;
                    // 若需要与PLC握手，可在这里写回“已接收/开始执行”
                    if (plc_worker.WriteRegisterAsync(1510, 8) != 1)
                        OutPut_Error_Log("main: failed to write D1510=8"); // 调用识别，并等待
                    last_mode = mode;

                    // Vision_Result_pose(0)+=recognise_pose_cache(0);
                    //  Vision_Result_pose(1)+=recognise_pose_cache(1);
                    // Vision_Result_pose(2)+=recognise_pose_cache(2);
                    // Vision_Result_pose(3)+=recognise_pose_cache(3);
                    // Vision_Result_pose(4)+=recognise_pose_cache(4);
                    // Vision_Result_pose(5)+=recognise_pose_cache(5);
                }
                else
                {
                    // std::cout << "pose1" << Vision_target_pose.col(0).transpose()<< std::endl;
                    // std::cout << "pose1" << Vision_target_pose.col(1).transpose()<< std::endl;
                    // std::cout << "pose1" << Vision_Result_pose.transpose()<< std::endl;
                    // 获取计算值
                    // Vision_target_pose_mean=(Vision_target_pose.col(0)+Vision_target_pose.col(1)+Vision_target_pose.col(2))/3.0;
                    // ANGLE_CONNECTOR_START=

                    VisionTestCounter = 0;
                }
            }
            break;
            case 30005: // 计算准备插入点
            {           // 识别3次求平均值
            }
            break;

            case 30007: // 进入准备插入点
            {
                // bool ok_enqueue = false;

                // Eigen::VectorXd deltpose(6);
                // deltpose<<0,0,0,-deg2rad(0.5),0,0;
                // ok_enqueue=arm.Enqueue_Cartesian_Line_ToolRelative(deltpose);
                // ok_enqueue = arm.Enqueue_Joint_PTP(ANGLE_CONNECTOR_START);

                std::cout << "Enqueue_Cartesian_Line ok=" << ok_enqueue
                          << " target_pose=" << ANGLE_CONNECTOR_START.transpose() << std::endl;
                /*if (ok_enqueue)
                {
                    // 若需要与PLC握手，可在这里写回“已接收/开始执行”
                    if (plc_worker.WriteRegisterAsync(1510, 200012) != 1)
                        OutPut_Error_Log("main: failed to write D1510=20004");
                }*/
                last_mode = mode;
                cmd_runsts = ok_enqueue;

                break;
            }
            break;
            case 30009: // 插入完成点
            {

                // bool ok_enqueue = false;

                // Eigen::VectorXd deltpose(6);
                // deltpose<<0,0,0,-deg2rad(0.5),0,0;
                // ok_enqueue=arm.Enqueue_Cartesian_Line_ToolRelative(deltpose);
                // ok_enqueue = arm.Enqueue_Joint_PTP(ANGLE_CONNECTOR_END);

                std::cout << "Enqueue_Cartesian_Line ok=" << ok_enqueue
                          << " target_pose=" << ANGLE_CONNECTOR_END.transpose() << std::endl;
                /*if (ok_enqueue)
                {
                    // 若需要与PLC握手，可在这里写回“已接收/开始执行”
                    if (plc_worker.WriteRegisterAsync(1510, 200012) != 1)
                        OutPut_Error_Log("main: failed to write D1510=20004");
                }*/
                cmd_runsts = ok_enqueue;
                last_mode = mode;
            }
            break; //
            }
            last_mode = mode;
        }
        else
        {
            // 查询状态：优先以规划器队列是否还在执行作为“是否完成”的判据。
            auto elapsed = std::chrono::steady_clock::now() - cmdstart;

            if (handeye_calib.active)
            {
                auto fail_case400 = [&](const std::string& reason, int err_code) {
                    handeye_calib.fail_reason = reason;
                    handeye_calib.phase = HandEyeCalibrationState::Phase::Failed;
                    handeye_calib.active = false;
                    g_handeye_active.store(false, std::memory_order_relaxed);
                    if (handeye_calib.speed_override_active)
                    {
                        apply_hmi_speed_pct(handeye_calib.speed_pct_before);
                        handeye_calib.speed_override_active = false;
                    }
                    if (handeye_calib.camera)
                    {
                        try { handeye_calib.camera->StopStream(); } catch (...) {}
                        handeye_calib.camera.reset();
                    }
                    std::cerr << "[main:case 400] failed: " << reason << std::endl;
                    publish_hmi_notice("case400 FAIL: " + CompactHandEyeReasonForHmi(reason));
                    std::lock_guard<std::mutex> lk(g_ui_st.m);
                    g_ui_st.last_errno = err_code;
                };

                // Keep HMI video/status widgets updated continuously during calibration.
                if (handeye_calib.camera)
                {
                    const auto now = std::chrono::steady_clock::now();
                    if (now - handeye_last_preview >= std::chrono::milliseconds(200))
                    {
                        cv::Mat rgb_preview;
                        cv::Mat depth_preview;
                        handeye_calib.camera->Get_Image(rgb_preview, depth_preview);
                        PublishHmiCameraFrame(rgb_preview);
                        {
                            std::lock_guard<std::mutex> lk(g_ui_st.m);
                            g_ui_st.camera_connected = !rgb_preview.empty();
                        }
                        handeye_last_preview = now;
                    }
                }

                if (handeye_calib.manual_mode)
                {
                    if (handeye_calib.accepted_samples >= kHandEyeRequiredSamples &&
                        handeye_calib.phase != HandEyeCalibrationState::Phase::Finalize)
                    {
                        handeye_calib.phase = HandEyeCalibrationState::Phase::Finalize;
                    }

                    if (handeye_calib.phase == HandEyeCalibrationState::Phase::Finalize)
                    {
                        std::array<double, 6> tool_to_camera_pose{};
                        std::string calib_error;
                        const bool ok = FinalizeHandEyeCalibration(handeye_calib, &tool_to_camera_pose, &calib_error);
                        if (!ok)
                        {
                            fail_case400("finalize failed: " + calib_error, -4012);
                            std::this_thread::sleep_for(std::chrono::milliseconds(8));
                            continue;
                        }

                        handeye_calib.tool_to_camera_pose_xyzrpy = tool_to_camera_pose;
                        handeye_calib.finalized = true;
                        handeye_calib.phase = HandEyeCalibrationState::Phase::Done;
                        handeye_calib.active = false;
                        g_handeye_active.store(false, std::memory_order_relaxed);
                        if (handeye_calib.speed_override_active)
                        {
                            apply_hmi_speed_pct(handeye_calib.speed_pct_before);
                            handeye_calib.speed_override_active = false;
                        }

                        Eigen::VectorXd pose_tool_to_cam(6);
                        for (int i = 0; i < 6; ++i)
                            pose_tool_to_cam[i] = tool_to_camera_pose[i];
                        const Eigen::Matrix4d T_tool_to_camera_new = PoseVecToMatrix(pose_tool_to_cam);
                        const Eigen::Matrix4d T_camera_to_tool_new = T_tool_to_camera_new.inverse();
                        const HandEyeConsistencyMetrics calib_metrics =
                            EvaluateHandEyeConsistency(handeye_calib.samples, T_camera_to_tool_new);
                        const bool pass_quality_gate =
                            calib_metrics.valid &&
                            calib_metrics.accepted_samples >= kHandEyeRequiredSamples &&
                            calib_metrics.translation_rmse_mm <= vision_handeye_max_translation_rmse_mm &&
                            calib_metrics.rotation_rmse_deg <= vision_handeye_max_rotation_rmse_deg;
                        if (pass_quality_gate || vision_handeye_force_apply)
                        {
                            vision_extrinsic_runtime = T_tool_to_camera_new;
                            shape_recognition = std::make_unique<ShapeRecognition>(
                                vision_intrinsic, vision_extrinsic_runtime, 4.5, 0.55);
                            vision_state = VisionRuntimeState{};
                            recognise_pose_valid = false;
                        }
                        {
                            std::lock_guard<std::mutex> lk(g_ui_st.m);
                            g_ui_st.last_errno = 0;
                        }
                        std::cout << "[main:case 400] calibration success: accepted_samples="
                                  << handeye_calib.accepted_samples
                                  << " output_dir=" << handeye_calib.out_dir
                                  << " tool_to_camera_pose=" << pose_tool_to_cam.transpose()
                                  << " quality(t_mm,r_deg)=("
                                  << calib_metrics.translation_rmse_mm << ","
                                  << calib_metrics.rotation_rmse_deg << ")"
                                  << " gate=(<= " << vision_handeye_max_translation_rmse_mm
                                  << " mm, <= " << vision_handeye_max_rotation_rmse_deg << " deg)"
                                  << " applied=" << ((pass_quality_gate || vision_handeye_force_apply) ? 1 : 0)
                                  << " force_apply=" << (vision_handeye_force_apply ? 1 : 0)
                                  << "\n";
                        if (!(pass_quality_gate || vision_handeye_force_apply))
                        {
                            std::cout << "[main:case 400] calibration kept for record only; "
                                      << "runtime visual extrinsic unchanged due to quality gate.\n";
                        }
                        {
                            std::ofstream verify(handeye_calib.out_dir / "validation_report.txt");
                            if (verify.is_open())
                            {
                                verify << "case=400\n";
                                verify << "camera=TOF_LuminWave_D3C\n";
                                verify << "accepted_samples=" << handeye_calib.accepted_samples << "\n";
                                verify << "required_samples=" << kHandEyeRequiredSamples << "\n";
                                verify << "consistency_translation_rmse_mm=" << calib_metrics.translation_rmse_mm << "\n";
                                verify << "consistency_rotation_rmse_deg=" << calib_metrics.rotation_rmse_deg << "\n";
                                verify << "gate_translation_rmse_mm=" << vision_handeye_max_translation_rmse_mm << "\n";
                                verify << "gate_rotation_rmse_deg=" << vision_handeye_max_rotation_rmse_deg << "\n";
                                verify << "gate_pass=" << (pass_quality_gate ? 1 : 0) << "\n";
                                verify << "runtime_applied=" << ((pass_quality_gate || vision_handeye_force_apply) ? 1 : 0) << "\n";
                            }
                        }
                        if (handeye_calib.camera)
                        {
                            try { handeye_calib.camera->StopStream(); } catch (...) {}
                            handeye_calib.camera.reset();
                        }
                        std::ostringstream notice;
                        notice << "case400 标定完成: accepted=" << handeye_calib.accepted_samples
                               << "/" << kHandEyeRequiredSamples
                               << ", t_rmse_mm=" << calib_metrics.translation_rmse_mm
                               << ", r_rmse_deg=" << calib_metrics.rotation_rmse_deg;
                        publish_hmi_notice(notice.str());
                        std::this_thread::sleep_for(std::chrono::milliseconds(8));
                        continue;
                    }

                    if (!handeye_calib.manual_capture_pending)
                    {
                        std::this_thread::sleep_for(std::chrono::milliseconds(8));
                        continue;
                    }
                    handeye_calib.manual_capture_pending = false;

                    if (handeye_calib.total_capture_attempts >= handeye_calib.max_capture_attempts)
                    {
                        fail_case400("capture attempts exhausted", -4010);
                        std::this_thread::sleep_for(std::chrono::milliseconds(8));
                        continue;
                    }

                    q_current = ec.Get_Joint_Angle();
                    if (q_current.size() != 6 || !q_current.allFinite())
                    {
                        fail_case400("invalid q feedback before capture", -4008);
                        std::this_thread::sleep_for(std::chrono::milliseconds(8));
                        continue;
                    }
                    if (!try_compute_tool_pose(q_current, &pose, "case400_manual_capture_pose"))
                    {
                        fail_case400("fk failed before capture", -4013);
                        std::this_thread::sleep_for(std::chrono::milliseconds(8));
                        continue;
                    }

                    const int sample_idx = static_cast<int>(handeye_calib.samples.size());
                    std::string quality_reason;
                    const bool sample_ok =
                        capture_handeye_sample(sample_idx, q_current, pose, pose, &quality_reason);
                    handeye_calib.total_capture_attempts += 1;

                    std::string manifest_error;
                    const bool manifest_ok = WriteHandEyeManifestCsv(handeye_calib, &manifest_error, 0);
                    if (!manifest_ok && !manifest_error.empty())
                    {
                        std::cout << "[main:case 400] manifest warning: " << manifest_error << "\n";
                    }

                    std::ostringstream notice;
                    notice << "case400 " << (sample_ok ? "OK" : "FAIL")
                           << " accepted=" << handeye_calib.accepted_samples
                           << "/" << kHandEyeRequiredSamples
                           << " attempts=" << handeye_calib.total_capture_attempts;
                    if (!sample_ok && !quality_reason.empty())
                        notice << " reason=" << CompactHandEyeReasonForHmi(quality_reason);
                    publish_hmi_notice(notice.str());
                    {
                        std::lock_guard<std::mutex> lk(g_ui_st.m);
                        g_ui_st.last_errno = sample_ok ? 0 : -4014;
                    }
                    std::cout << "[main:case 400][manual] sample_idx=" << sample_idx
                              << " ok=" << (sample_ok ? 1 : 0)
                              << " accepted=" << handeye_calib.accepted_samples
                              << "/" << kHandEyeRequiredSamples
                              << " attempts=" << handeye_calib.total_capture_attempts
                              << (quality_reason.empty() ? "" : (" reason=" + quality_reason))
                              << "\n";

                    if (handeye_calib.accepted_samples >= kHandEyeRequiredSamples)
                    {
                        handeye_calib.phase = HandEyeCalibrationState::Phase::Finalize;
                    }

                    std::this_thread::sleep_for(std::chrono::milliseconds(8));
                    continue;
                }

                const auto now = std::chrono::steady_clock::now();
                switch (handeye_calib.phase)
                {
                case HandEyeCalibrationState::Phase::PlanTarget:
                {
                    double j5_min_delta = 0.0;
                    double j5_max_delta = 0.0;
                    const bool j5_coverage_ok =
                        IsHandEyeJ5CoverageSatisfied(handeye_calib, &j5_min_delta, &j5_max_delta);
                    const double j5_limit = std::max(0.0, handeye_calib.joint_delta_limit_rad[4]);
                    const double j5_tol = HandEyeJ5CoverageToleranceRad();
                    if (handeye_calib.accepted_samples >= kHandEyeRequiredSamples && j5_coverage_ok)
                    {
                        std::cout << "[main:case 400][strict] reached required accepted samples="
                                  << handeye_calib.accepted_samples
                                  << " and J5 coverage satisfied"
                                  << " j5_delta_deg=[" << (j5_min_delta * 180.0 / M_PI)
                                  << "," << (j5_max_delta * 180.0 / M_PI) << "]"
                                  << " target_deg=+-" << (j5_limit * 180.0 / M_PI)
                                  << " tol_deg=" << (j5_tol * 180.0 / M_PI)
                                  << ", enter finalize\n";
                        handeye_calib.phase = HandEyeCalibrationState::Phase::Finalize;
                        break;
                    }
                    if (handeye_calib.accepted_samples >= kHandEyeRequiredSamples && !j5_coverage_ok)
                    {
                        std::cout << "[main:case 400][strict] accepted samples reached but J5 coverage pending"
                                  << " accepted=" << handeye_calib.accepted_samples
                                  << " j5_delta_deg=[" << (j5_min_delta * 180.0 / M_PI)
                                  << "," << (j5_max_delta * 180.0 / M_PI) << "]"
                                  << " target_deg=+-" << (j5_limit * 180.0 / M_PI)
                                  << " tol_deg=" << (j5_tol * 180.0 / M_PI) << "\n";
                    }
                    if (handeye_calib.total_capture_attempts >= handeye_calib.max_capture_attempts)
                    {
                        if (handeye_calib.accepted_samples >= kHandEyeRequiredSamples && j5_coverage_ok)
                        {
                            handeye_calib.phase = HandEyeCalibrationState::Phase::Finalize;
                            break;
                        }
                        if (handeye_calib.accepted_samples >= kHandEyeRequiredSamples && !j5_coverage_ok)
                        {
                            std::ostringstream oss;
                            oss << "capture attempts exhausted before J5 coverage"
                                << " j5_delta_deg=[" << (j5_min_delta * 180.0 / M_PI)
                                << "," << (j5_max_delta * 180.0 / M_PI) << "]"
                                << " target_deg=+-" << (j5_limit * 180.0 / M_PI);
                            fail_case400(oss.str(), -4010);
                            break;
                        }
                        fail_case400("capture attempts exhausted", -4010);
                        break;
                    }
                    if (handeye_calib.targets.empty())
                    {
                        fail_case400("no sampling targets generated", -4011);
                        break;
                    }
                    if (arm.Is_Motion_Active() || arm.Has_Pending_Motion())
                    {
                        break;
                    }

                    q_current = ec.Get_Joint_Angle();
                    if (q_current.size() != 6 || !q_current.allFinite())
                    {
                        fail_case400("invalid q feedback before planning", -4008);
                        break;
                    }
                    ctx.arm->SyncToFeedbackIdle(q_current, false);

                    const auto per_move_delta_limit_rad = HandEyePerMoveDeltaLimitsRad();
                    const double min_plan_move_inf_rad = std::clamp(
                        getenv_double_main("HAND_EYE_MIN_PLAN_MOVE_INF_RAD", 0.01), 0.0005, 0.5);
                    const int target_reject_streak_skip = std::clamp(
                        getenv_int_main("HAND_EYE_TARGET_REJECT_STREAK_SKIP", 2), 1, 20);
                    const double target_reject_penalty = std::clamp(
                        getenv_double_main("HAND_EYE_TARGET_REJECT_PENALTY", 1000.0), 0.0, 1.0e6);
                    const std::size_t target_count = handeye_calib.targets.size();
                    const double j5_req = std::max(0.0, j5_limit - j5_tol);
                    const double gap_low_cur = std::max(0.0, j5_min_delta + j5_req);
                    const double gap_high_cur = std::max(0.0, j5_req - j5_max_delta);
                    const double q5_cur_delta = q_current[4] - handeye_calib.q_center_hw[4];
                    const double min_synth_move_inf_rad = std::clamp(
                        getenv_double_main("HAND_EYE_SYNTH_MIN_MOVE_INF_RAD", 0.12), 0.01, 1.0);

                    struct PlanCandidate
                    {
                        int target_idx{-1};
                        std::size_t seq_rank{0};
                        bool synthetic_j5{false};
                        Eigen::VectorXd target_pose;
                        Eigen::VectorXd q_goal_hw;
                        double score{0.0};
                        double j5_delta{0.0};
                    };
                    std::vector<PlanCandidate> candidates;
                    candidates.reserve(target_count + 8);

                    auto push_j5_coverage_candidate = [&](double dq_target_rad,
                                                          std::size_t seq_rank,
                                                          const char* tag) {
                        Eigen::VectorXd q_goal_hw = q_current;
                        if (q_goal_hw.size() != 6 || !q_goal_hw.allFinite() ||
                            handeye_calib.q_center_hw.size() != 6 || !handeye_calib.q_center_hw.allFinite())
                        {
                            return;
                        }
                        q_goal_hw[4] = handeye_calib.q_center_hw[4] + dq_target_rad;
                        if (!std::isfinite(q_goal_hw[4]))
                            return;
                        std::string joint_window_reason;
                        if (!CheckHandEyeJointWindow(handeye_calib.q_center_hw,
                                                     q_goal_hw,
                                                     handeye_calib.joint_delta_limit_rad,
                                                     &joint_window_reason))
                        {
                            return;
                        }
                        if (!CheckHandEyeJointWindow(q_current,
                                                     q_goal_hw,
                                                     per_move_delta_limit_rad,
                                                     &joint_window_reason))
                        {
                            return;
                        }
                        const double move_inf = (q_goal_hw - q_current).cwiseAbs().maxCoeff();
                        if (move_inf < min_synth_move_inf_rad)
                            return;
                        const double dq5 = q_goal_hw[4] - handeye_calib.q_center_hw[4];
                        const double new_min = std::min(j5_min_delta, dq5);
                        const double new_max = std::max(j5_max_delta, dq5);
                        const double gap_low_new = std::max(0.0, new_min + j5_req);
                        const double gap_high_new = std::max(0.0, j5_req - new_max);
                        const double improvement =
                            (gap_low_cur + gap_high_cur) - (gap_low_new + gap_high_new);

                        Eigen::VectorXd target_pose = handeye_calib.pose_center;
                        (void)try_compute_tool_pose(q_goal_hw, &target_pose, "case400_j5_coverage_target");

                        PlanCandidate cand;
                        cand.target_idx = -1;
                        cand.seq_rank = seq_rank;
                        cand.synthetic_j5 = true;
                        cand.target_pose = target_pose;
                        cand.q_goal_hw = q_goal_hw;
                        cand.j5_delta = dq5;
                        cand.score = 1.0e7 + (improvement * 10000.0) + (std::abs(dq5) * 10.0) - (move_inf * 10.0);
                        candidates.push_back(std::move(cand));

                        std::cout << "[main:case 400][strict] add_j5_coverage_candidate"
                                  << " tag=" << tag
                                  << " dq5_deg=" << (dq5 * 180.0 / M_PI)
                                  << " move_inf=" << move_inf
                                  << "\n";
                    };

                    if (handeye_calib.accepted_samples >= kHandEyeRequiredSamples && !j5_coverage_ok)
                    {
                        const double pos_need = std::max(0.0, j5_req - j5_max_delta);
                        const double neg_need = std::max(0.0, j5_min_delta + j5_req);
                        const bool both_missing = (pos_need > 1e-6) && (neg_need > 1e-6);
                        const bool near_extreme =
                            std::isfinite(q5_cur_delta) && (std::abs(q5_cur_delta) > (j5_req * 0.75));
                        if (both_missing && near_extreme)
                        {
                            // Bridge through center to prevent oscillating at one extreme.
                            push_j5_coverage_candidate(0.0, 0, "bridge_center");
                        }
                        const bool prefer_neg_first = both_missing && (handeye_calib.j5_synth_last_fail_sign > 0);
                        if (prefer_neg_first)
                        {
                            if (neg_need > 1e-6)
                            {
                                push_j5_coverage_candidate(-j5_req, 1, "neg_req");
                                push_j5_coverage_candidate(-j5_limit, 2, "neg_lim");
                            }
                            if (pos_need > 1e-6)
                            {
                                push_j5_coverage_candidate(+j5_req, 3, "pos_req");
                                push_j5_coverage_candidate(+j5_limit, 4, "pos_lim");
                            }
                        }
                        else
                        {
                            if (pos_need > 1e-6)
                            {
                                push_j5_coverage_candidate(+j5_req, 1, "pos_req");
                                push_j5_coverage_candidate(+j5_limit, 2, "pos_lim");
                            }
                            if (neg_need > 1e-6)
                            {
                                push_j5_coverage_candidate(-j5_req, 3, "neg_req");
                                push_j5_coverage_candidate(-j5_limit, 4, "neg_lim");
                            }
                        }
                    }

                    bool plan_success = false;
                    std::string last_skip_reason = "none";
                    for (std::size_t tried = 0; tried < target_count; ++tried)
                    {
                        const std::size_t target_idx = handeye_calib.next_target_idx % target_count;
                        handeye_calib.next_target_idx += 1;
                        const Eigen::VectorXd target_pose = handeye_calib.targets[target_idx];
                        if (target_pose.size() != 6 || !target_pose.allFinite())
                        {
                            last_skip_reason = "target_pose_invalid";
                            continue;
                        }
                        const int reject_streak =
                            (target_idx < handeye_calib.target_reject_streak.size())
                                ? handeye_calib.target_reject_streak[target_idx]
                                : 0;
                        if (reject_streak >= target_reject_streak_skip)
                        {
                            std::ostringstream oss;
                            oss << "target#" << target_idx << " reject_streak=" << reject_streak
                                << " >= " << target_reject_streak_skip;
                            last_skip_reason = oss.str();
                            continue;
                        }

                        const Eigen::Matrix4d T_target = PoseVecToMatrix(target_pose);
                        const pinocchio::SE3 target_tcp(T_target.block<3, 3>(0, 0), T_target.block<3, 1>(0, 3));
                        RobotArm::PlanReport ik_rep;
                        Eigen::VectorXd q_goal_hw;
                        const bool ik_ok =
                            ctx.arm->Debug_SolveIK_TcpSE3(q_current, target_tcp, &q_goal_hw, &ik_rep);
                        PrintPlanReport("case400_auto_IK", ik_rep);
                        if (!ik_ok || q_goal_hw.size() != 6 || !q_goal_hw.allFinite())
                        {
                            last_skip_reason = "IK failed";
                            continue;
                        }

                        std::string joint_window_reason;
                        if (!CheckHandEyeJointWindow(handeye_calib.q_center_hw,
                                                     q_goal_hw,
                                                     handeye_calib.joint_delta_limit_rad,
                                                     &joint_window_reason))
                        {
                            last_skip_reason = "joint window reject: " + joint_window_reason;
                            continue;
                        }
                        if (!CheckHandEyeJointWindow(q_current,
                                                     q_goal_hw,
                                                     per_move_delta_limit_rad,
                                                     &joint_window_reason))
                        {
                            last_skip_reason = "per-move reject: " + joint_window_reason;
                            continue;
                        }
                        const double dq5 = q_goal_hw[4] - handeye_calib.q_center_hw[4];
                        const double new_min = std::min(j5_min_delta, dq5);
                        const double new_max = std::max(j5_max_delta, dq5);
                        const double gap_low_new = std::max(0.0, new_min + j5_req);
                        const double gap_high_new = std::max(0.0, j5_req - new_max);
                        const double improvement =
                            (gap_low_cur + gap_high_cur) - (gap_low_new + gap_high_new);
                        const double move_inf = (q_goal_hw - q_current).cwiseAbs().maxCoeff();
                        if (move_inf < min_plan_move_inf_rad)
                        {
                            std::ostringstream oss;
                            oss << "move too small: inf=" << move_inf
                                << " < min=" << min_plan_move_inf_rad;
                            last_skip_reason = oss.str();
                            continue;
                        }
                        const double score =
                            (improvement * 10000.0) + (std::abs(dq5) * 5.0) - (move_inf * 10.0) -
                            (static_cast<double>(reject_streak) * target_reject_penalty) -
                            (static_cast<double>(tried) * 1e-3);

                        PlanCandidate cand;
                        cand.target_idx = static_cast<int>(target_idx);
                        cand.seq_rank = tried;
                        cand.target_pose = target_pose;
                        cand.q_goal_hw = q_goal_hw;
                        cand.score = score;
                        cand.j5_delta = dq5;
                        candidates.push_back(std::move(cand));
                    }

                    if (!candidates.empty())
                    {
                        std::sort(candidates.begin(), candidates.end(),
                                  [](const PlanCandidate& a, const PlanCandidate& b) {
                                      if (std::abs(a.score - b.score) > 1e-9)
                                          return a.score > b.score;
                                      return a.seq_rank < b.seq_rank;
                                  });
                    }

                    for (const auto& cand : candidates)
                    {
                        RobotArm::PlanReport movej_rep;
                        robot::TimeParameterizationResult movej_tr;
                        const bool movej_plan_ok =
                            ctx.arm->SelfTest_MoveJ(q_current, cand.q_goal_hw, nullptr, &movej_rep, &movej_tr);
                        PrintPlanReport("case400_auto_MoveJ", movej_rep);
                        const double movej_vratio_cap = std::clamp(
                            getenv_double_main("HAND_EYE_MOVEJ_MAX_V_RATIO", 0.98), 0.20, 1.00);
                        const double movej_aratio_cap = std::clamp(
                            getenv_double_main("HAND_EYE_MOVEJ_MAX_A_RATIO", 0.80), 0.20, 1.00);
                        const double movej_jratio_cap = std::clamp(
                            getenv_double_main("HAND_EYE_MOVEJ_MAX_J_RATIO", 0.80), 0.20, 1.00);
                        std::string movej_reason;
                        bool enqueue_ok = movej_plan_ok && movej_tr.ok;
                        if (enqueue_ok)
                        {
                            const bool ratio_ok =
                                std::isfinite(movej_rep.max_v_ratio) &&
                                std::isfinite(movej_rep.max_a_ratio) &&
                                std::isfinite(movej_rep.max_j_ratio) &&
                                movej_rep.max_v_ratio <= movej_vratio_cap + 1e-9 &&
                                movej_rep.max_a_ratio <= movej_aratio_cap + 1e-9 &&
                                movej_rep.max_j_ratio <= movej_jratio_cap + 1e-9;
                            if (!ratio_ok)
                            {
                                enqueue_ok = false;
                                std::ostringstream oss;
                                oss << "MoveJ ratio reject v/a/j=("
                                    << movej_rep.max_v_ratio << ","
                                    << movej_rep.max_a_ratio << ","
                                    << movej_rep.max_j_ratio << ") caps=("
                                    << movej_vratio_cap << ","
                                    << movej_aratio_cap << ","
                                    << movej_jratio_cap << ")";
                                movej_reason = oss.str();
                            }
                        }
                        if (enqueue_ok)
                        {
                            enqueue_ok = ctx.arm->Enqueue_Preplanned_TimeResult(movej_tr, "case400_auto_MoveJ");
                            if (!enqueue_ok)
                                movej_reason = "enqueue_preplanned_movej_failed";
                        }
                        if (!enqueue_ok)
                        {
                            last_skip_reason = movej_reason.empty() ? "preplanned MoveJ enqueue failed" : movej_reason;
                            continue;
                        }

                        handeye_calib.active_target_pose = cand.target_pose;
                        handeye_calib.active_target_q_goal_hw = cand.q_goal_hw;
                        handeye_calib.active_start_q_hw = q_current;
                        handeye_calib.active_target_idx = static_cast<int>(cand.target_idx);
                        handeye_calib.active_plan_delta_inf =
                            (cand.q_goal_hw - q_current).cwiseAbs().maxCoeff();
                        handeye_calib.capture_retry_same_pose = 0;
                        handeye_calib.settle_ok_consec = 0;
                        const double planned_total_s = movej_tr.report.total_time_s;
                        const auto timeout_move = estimate_timeout_from_joint_delta(q_current, cand.q_goal_hw) +
                                                  std::chrono::milliseconds(1200);
                        handeye_calib.phase_deadline = now + timeout_move;
                        handeye_calib.phase = HandEyeCalibrationState::Phase::WaitMotionSettle;
                        std::cout << "[main:case 400] move target#" << cand.target_idx
                                  << " accepted=" << handeye_calib.accepted_samples
                                  << " attempts=" << handeye_calib.total_capture_attempts
                                  << " q_goal_hw=" << cand.q_goal_hw.transpose()
                                  << " q5_delta_deg=" << (cand.j5_delta * 180.0 / M_PI)
                                  << " plan_total_s=" << planned_total_s << "\n";
                        plan_success = true;
                        break;
                    }
                    if (!plan_success)
                    {
                        fail_case400("no feasible relative targets in current pose: " + last_skip_reason, -4011);
                    }
                    break;
                }
                case HandEyeCalibrationState::Phase::WaitMotionSettle:
                {
                    q_current = ec.Get_Joint_Angle();
                    if (q_current.size() != 6 || !q_current.allFinite())
                    {
                        handeye_calib.settle_ok_consec = 0;
                        break;
                    }
                    if (now > handeye_calib.phase_deadline)
                    {
                        ctx.arm->Stop_Motion();
                        const double goal_err_inf =
                            (q_current - handeye_calib.active_target_q_goal_hw).cwiseAbs().maxCoeff();
                        const double moved_inf =
                            (q_current - handeye_calib.active_start_q_hw).cwiseAbs().maxCoeff();
                        std::cout << "[main:case 400] motion settle timeout, skip current target"
                                  << " goal_err_inf=" << goal_err_inf
                                  << " moved_inf=" << moved_inf
                                  << " planned_delta_inf=" << handeye_calib.active_plan_delta_inf
                                  << "\n";
                        handeye_calib.phase = HandEyeCalibrationState::Phase::PlanTarget;
                        break;
                    }
                    if (arm.Is_Motion_Active() || arm.Has_Pending_Motion())
                    {
                        handeye_calib.settle_ok_consec = 0;
                        break;
                    }

                    const double settle_goal_tol_rad = std::clamp(
                        getenv_double_main("HAND_EYE_SETTLE_GOAL_TOL_RAD", 0.01), 0.001, 0.05);
                    const double settle_dq_tol_rad_s = std::clamp(
                        getenv_double_main("HAND_EYE_SETTLE_DQ_TOL_RAD_S", 0.015), 0.001, 0.08);
                    const double settle_motion_ratio = std::clamp(
                        getenv_double_main("HAND_EYE_SETTLE_MIN_MOVE_RATIO", 0.15), 0.05, 0.8);
                    const double settle_motion_min_rad = std::clamp(
                        getenv_double_main("HAND_EYE_SETTLE_MIN_MOVE_RAD", 0.0015), 0.0002, 0.02);
                    const double goal_err_inf =
                        (q_current - handeye_calib.active_target_q_goal_hw).cwiseAbs().maxCoeff();
                    const bool goal_ok = std::isfinite(goal_err_inf) && (goal_err_inf <= settle_goal_tol_rad);
                    Eigen::VectorXd dq_out_hw;
                    double dq_inf = std::numeric_limits<double>::infinity();
                    if (arm.TryGet_Last_Dq_Out_Hw(dq_out_hw) &&
                        dq_out_hw.size() == 6 && dq_out_hw.allFinite())
                    {
                        dq_inf = dq_out_hw.cwiseAbs().maxCoeff();
                    }
                    const bool vel_ok = std::isfinite(dq_inf) && (dq_inf <= settle_dq_tol_rad_s);
                    const double moved_inf =
                        (q_current - handeye_calib.active_start_q_hw).cwiseAbs().maxCoeff();
                    const double expected_delta =
                        std::max(0.0, handeye_calib.active_plan_delta_inf);
                    const bool expect_motion = expected_delta > (settle_motion_min_rad * 1.5);
                    const double required_move =
                        std::clamp(expected_delta * settle_motion_ratio,
                                   settle_motion_min_rad,
                                   0.02);
                    const bool moved_ok = !expect_motion ||
                                          (std::isfinite(moved_inf) && moved_inf >= required_move);
                    if (goal_ok && vel_ok && moved_ok)
                        handeye_calib.settle_ok_consec += 1;
                    else
                        handeye_calib.settle_ok_consec = 0;
                    if (handeye_calib.settle_ok_consec >= 3)
                    {
                        handeye_calib.capture_invalid_q_consec = 0;
                        handeye_calib.phase = HandEyeCalibrationState::Phase::CaptureSample;
                        handeye_calib.phase_deadline =
                            now + std::chrono::seconds(kHandEyeCaptureDelaySec);
                        std::cout << "[main:case 400][strict] settle_ok hold_before_capture_s="
                                  << kHandEyeCaptureDelaySec << "\n";
                    }
                    break;
                }
                case HandEyeCalibrationState::Phase::CaptureSample:
                {
                    if (now < handeye_calib.phase_deadline)
                        break;
                    if (handeye_calib.total_capture_attempts >= handeye_calib.max_capture_attempts)
                    {
                        fail_case400("capture attempts exhausted", -4010);
                        break;
                    }
                    q_current = ec.Get_Joint_Angle();
                    if (q_current.size() != 6 || !q_current.allFinite())
                    {
                        const int max_invalid_q_retry = std::clamp(
                            getenv_int_main("HAND_EYE_CAPTURE_INVALID_Q_RETRY", 40), 1, 500);
                        handeye_calib.capture_invalid_q_consec += 1;
                        if (handeye_calib.capture_invalid_q_consec <= max_invalid_q_retry)
                        {
                            if (handeye_calib.capture_invalid_q_consec == 1 ||
                                (handeye_calib.capture_invalid_q_consec % 10) == 0)
                            {
                                std::cout << "[main:case 400] invalid q feedback before capture, retry"
                                          << " count=" << handeye_calib.capture_invalid_q_consec
                                          << "/" << max_invalid_q_retry << "\n";
                            }
                            handeye_calib.phase_deadline = now + std::chrono::milliseconds(100);
                            break;
                        }
                        fail_case400("invalid q feedback before capture", -4008);
                        break;
                    }
                    handeye_calib.capture_invalid_q_consec = 0;
                    if (!try_compute_tool_pose(q_current, &pose, "case400_capture_pose"))
                    {
                        fail_case400("fk failed before capture", -4013);
                        break;
                    }
                    const int sample_idx = static_cast<int>(handeye_calib.samples.size());
                    std::string quality_reason;
                    const bool sample_ok =
                        capture_handeye_sample(sample_idx,
                                               q_current,
                                               pose,
                                               handeye_calib.active_target_pose,
                                               &quality_reason);
                    handeye_calib.total_capture_attempts += 1;
                    if (handeye_calib.active_target_idx >= 0 &&
                        static_cast<std::size_t>(handeye_calib.active_target_idx) < handeye_calib.target_reject_streak.size())
                    {
                        int& streak = handeye_calib.target_reject_streak[static_cast<std::size_t>(handeye_calib.active_target_idx)];
                        if (sample_ok)
                            streak = 0;
                        else
                            streak = std::min(streak + 1, 1000);
                    }
                    std::string manifest_error;
                    const bool manifest_ok = WriteHandEyeManifestCsv(handeye_calib, &manifest_error, 0);
                    if (!manifest_ok && !manifest_error.empty())
                    {
                        std::cout << "[main:case 400] manifest warning: " << manifest_error << "\n";
                    }
                    std::cout << "[main:case 400] capture sample_idx=" << sample_idx
                              << " ok=" << (sample_ok ? 1 : 0)
                              << " accepted_total=" << handeye_calib.accepted_samples
                              << " attempts=" << handeye_calib.total_capture_attempts
                              << (quality_reason.empty() ? "" : (" reason=" + quality_reason))
                              << "\n";

                    if (sample_ok)
                    {
                        handeye_calib.j5_synth_last_fail_sign = 0;
                        handeye_calib.capture_retry_same_pose = 0;
                        handeye_calib.phase = HandEyeCalibrationState::Phase::PlanTarget;
                    }
                    else if (ShouldRetryHandEyeSamePose(quality_reason) &&
                             handeye_calib.capture_retry_same_pose < handeye_calib.max_capture_retry_same_pose)
                    {
                        handeye_calib.capture_retry_same_pose += 1;
                        handeye_calib.phase_deadline = now + std::chrono::milliseconds(220);
                        std::cout << "[main:case 400] recapture same pose retry="
                                  << handeye_calib.capture_retry_same_pose << "\n";
                    }
                    else
                    {
                        handeye_calib.capture_retry_same_pose = 0;
                        if (handeye_calib.active_target_idx < 0 &&
                            q_current.size() == 6 && handeye_calib.q_center_hw.size() == 6 &&
                            q_current.allFinite() && handeye_calib.q_center_hw.allFinite())
                        {
                            const double dq5 = q_current[4] - handeye_calib.q_center_hw[4];
                            if (std::isfinite(dq5) && std::abs(dq5) > (10.0 * M_PI / 180.0))
                            {
                                handeye_calib.j5_synth_last_fail_sign = (dq5 > 0.0) ? 1 : -1;
                                std::cout << "[main:case 400][strict] synthetic_j5_fail_sign="
                                          << handeye_calib.j5_synth_last_fail_sign
                                          << " dq5_deg=" << (dq5 * 180.0 / M_PI) << "\n";
                            }
                        }
                        if (!quality_reason.empty() && !ShouldRetryHandEyeSamePose(quality_reason))
                        {
                            std::cout << "[main:case 400] skip recapture same pose reason="
                                      << quality_reason << "\n";
                        }
                        handeye_calib.phase = HandEyeCalibrationState::Phase::PlanTarget;
                    }
                    break;
                }
                case HandEyeCalibrationState::Phase::Finalize:
                {
                    std::array<double, 6> tool_to_camera_pose{};
                    std::string calib_error;
                    const bool ok = FinalizeHandEyeCalibration(handeye_calib, &tool_to_camera_pose, &calib_error);
                    if (!ok)
                    {
                        fail_case400("finalize failed: " + calib_error, -4012);
                        break;
                    }

                    handeye_calib.tool_to_camera_pose_xyzrpy = tool_to_camera_pose;
                    handeye_calib.finalized = true;
                    handeye_calib.phase = HandEyeCalibrationState::Phase::Done;
                    handeye_calib.active = false;
                    g_handeye_active.store(false, std::memory_order_relaxed);
                    if (handeye_calib.speed_override_active)
                    {
                        apply_hmi_speed_pct(handeye_calib.speed_pct_before);
                        handeye_calib.speed_override_active = false;
                    }

                    Eigen::VectorXd pose_tool_to_cam(6);
                    for (int i = 0; i < 6; ++i)
                        pose_tool_to_cam[i] = tool_to_camera_pose[i];
                    const Eigen::Matrix4d T_tool_to_camera_new = PoseVecToMatrix(pose_tool_to_cam);
                    const Eigen::Matrix4d T_camera_to_tool_new = T_tool_to_camera_new.inverse();
                    const HandEyeConsistencyMetrics calib_metrics =
                        EvaluateHandEyeConsistency(handeye_calib.samples, T_camera_to_tool_new);
                    const bool pass_quality_gate =
                        calib_metrics.valid &&
                        calib_metrics.accepted_samples >= kHandEyeRequiredSamples &&
                        calib_metrics.translation_rmse_mm <= vision_handeye_max_translation_rmse_mm &&
                        calib_metrics.rotation_rmse_deg <= vision_handeye_max_rotation_rmse_deg;
                    if (pass_quality_gate || vision_handeye_force_apply)
                    {
                        vision_extrinsic_runtime = T_tool_to_camera_new;
                        shape_recognition = std::make_unique<ShapeRecognition>(
                            vision_intrinsic, vision_extrinsic_runtime, 4.5, 0.55);
                        vision_state = VisionRuntimeState{};
                        recognise_pose_valid = false;
                    }
                    {
                        std::lock_guard<std::mutex> lk(g_ui_st.m);
                        g_ui_st.last_errno = 0;
                    }
                    std::cout << "[main:case 400] calibration success: accepted_samples="
                              << handeye_calib.accepted_samples
                              << " output_dir=" << handeye_calib.out_dir
                              << " tool_to_camera_pose=" << pose_tool_to_cam.transpose()
                              << " quality(t_mm,r_deg)=("
                              << calib_metrics.translation_rmse_mm << ","
                              << calib_metrics.rotation_rmse_deg << ")"
                              << " gate=(<= " << vision_handeye_max_translation_rmse_mm
                              << " mm, <= " << vision_handeye_max_rotation_rmse_deg << " deg)"
                              << " applied=" << ((pass_quality_gate || vision_handeye_force_apply) ? 1 : 0)
                              << " force_apply=" << (vision_handeye_force_apply ? 1 : 0)
                              << "\n";
                    if (!(pass_quality_gate || vision_handeye_force_apply))
                    {
                        std::cout << "[main:case 400] calibration kept for record only; "
                                  << "runtime visual extrinsic unchanged due to quality gate.\n";
                    }
                    {
                        std::ofstream verify(handeye_calib.out_dir / "validation_report.txt");
                        if (verify.is_open())
                        {
                            verify << "case=400\n";
                            verify << "camera=TOF_LuminWave_D3C\n";
                            verify << "accepted_samples=" << handeye_calib.accepted_samples << "\n";
                            verify << "required_samples=" << kHandEyeRequiredSamples << "\n";
                            verify << "consistency_translation_rmse_mm=" << calib_metrics.translation_rmse_mm << "\n";
                            verify << "consistency_rotation_rmse_deg=" << calib_metrics.rotation_rmse_deg << "\n";
                            verify << "gate_translation_rmse_mm=" << vision_handeye_max_translation_rmse_mm << "\n";
                            verify << "gate_rotation_rmse_deg=" << vision_handeye_max_rotation_rmse_deg << "\n";
                            verify << "gate_pass=" << (pass_quality_gate ? 1 : 0) << "\n";
                            verify << "runtime_applied=" << ((pass_quality_gate || vision_handeye_force_apply) ? 1 : 0) << "\n";
                        }
                    }
                    if (handeye_calib.camera)
                    {
                        try { handeye_calib.camera->StopStream(); } catch (...) {}
                        handeye_calib.camera.reset();
                    }
                    break;
                }
                case HandEyeCalibrationState::Phase::Done:
                case HandEyeCalibrationState::Phase::Failed:
                case HandEyeCalibrationState::Phase::Idle:
                default:
                    break;
                }

                std::this_thread::sleep_for(std::chrono::milliseconds(8));
                continue;
            }

            // ========== 识别模式（8）：使用 camera_test 同源链路，成功则写回 30003 ==========
            if (mode == 8 && !vision_done)
            {
                if (!vision_camera || !vision_detector)
                {
                    try
                    {
                        vision_camera = std::make_unique<LuminWaveD3CRGBD>();
                        vision_detector = std::make_unique<OnnxRuntimeYOLO>(
                            ONNXRUNTIME_MODEL_DIR,
                            std::vector<std::string>{"circle"},
                            0.1,
                            0.1,
                            false);
                    }
                    catch (const std::exception& e)
                    {
                        std::cerr << "[VISION] lazy init exception: " << e.what() << std::endl;
                        vision_camera.reset();
                        vision_detector.reset();
                    }
                    catch (...)
                    {
                        std::cerr << "[VISION] lazy init unknown exception" << std::endl;
                        vision_camera.reset();
                        vision_detector.reset();
                    }
                }

                std::string vision_reason;
                if (vision_camera && vision_detector &&
                    TrySolveVisionPoseOnce(vision_camera.get(),
                                           vision_detector.get(),
                                           shape_recognition.get(),
                                           vision_intrinsic,
                                           vision_extrinsic_runtime,
                                           &vision_state,
                                           &recognise_pose_cache,
                                           &vision_reason))
                {
                    recognise_pose_valid = true;
                    vision_done = true;
                    Vision_Result_pose = recognise_pose_cache;

                    if (Vision_Result_pose.size() == 6 && Vision_Result_pose.allFinite())
                    {
                        Eigen::Matrix<double, 6, 1> pose6;
                        pose6 = Vision_Result_pose.head<6>();
                        g_recognise_pose_pub.publish(pose6);
                    }

                    std::cout << "[VISION] pose=" << Vision_Result_pose.transpose() << std::endl;
                    VisionTestCounter += 1;
                    plc_worker.WriteRegisterAsync(1510, 30003);

                    // 释放相机，避免与手眼标定流程（mode=400）竞争设备句柄。
                    vision_camera.reset();
                    vision_detector.reset();
                }
                else
                {
                    recognise_pose_valid = false;
                }

                if (!vision_done && elapsed > std::chrono::seconds(30))
                {
                    static auto last_log = std::chrono::steady_clock::time_point{};
                    auto now = std::chrono::steady_clock::now();
                    if (last_log.time_since_epoch().count() == 0 || (now - last_log) > std::chrono::seconds(30))
                    {
                        std::cout << "[VISION] waiting... reason="
                                  << (vision_reason.empty() ? "no valid pose yet" : vision_reason)
                                  << std::endl;
                        last_log = now;
                    }
                }

                // 识别模式下，不做运动完成检测
                std::this_thread::sleep_for(std::chrono::milliseconds(8));
                continue;
            }
            // case90001: 超时保护（避免一直等待导致不导出/不停止日志）
            if (auto_active.load(std::memory_order_relaxed) &&
                std::chrono::steady_clock::now() > deadline)
            {
                std::cerr << "[main] TIMEOUT -> Stop_Motion + Dump CSV" << std::endl;

                ctx.arm->Stop_Motion();
                std::this_thread::sleep_for(std::chrono::milliseconds(200));

                g_rtlog_enable.store(false, std::memory_order_relaxed);
                DumpRtLogToCsv(g_rtlog_path);

                std::cerr << "[main] timeout dumped: " << g_rtlog_path << std::endl;

                auto_dumped.store(true, std::memory_order_relaxed);
                auto_active.store(false, std::memory_order_relaxed);

                // 结束本次命令执行状态（避免卡在 cmd_runsts）
                cmd_runsts = false;
                completion_sent = true;
                motion_started = false;
                tracked_motion_mode = -1;
            }

            if (cmd_runsts)
            { // 机器人状态查询
                if (ok_enqueue)
                {
                    const auto motion_elapsed = std::chrono::steady_clock::now() - cmdstart;
                    const bool treat_as_complete = motion_completion_ready(motion_elapsed);

                    if (treat_as_complete)
                    {
                        // case90001: 自动 Dump + Stop log（闭环）
                        if (auto_active.load(std::memory_order_relaxed) &&
                            !auto_dumped.load(std::memory_order_relaxed))
                        {
                            // 先额外记录一点点停止后的回落段（可按需调整）
                            std::this_thread::sleep_for(std::chrono::milliseconds(200));

                            g_rtlog_enable.store(false, std::memory_order_relaxed);
                            DumpRtLogToCsv(g_rtlog_path);

                            std::cout << "[main] auto dumped: " << g_rtlog_path << std::endl;

                            auto_dumped.store(true, std::memory_order_relaxed);
                            auto_active.store(false, std::memory_order_relaxed);
                        }

                        const int completed_mode = (tracked_motion_mode >= 0) ? tracked_motion_mode : mode;
                        std::cout << "Motion complete (mode=" << completed_mode << ")" << std::endl;
                        Eigen::VectorXd q_complete = ec.Get_Joint_Angle();
                        if (q_complete.size() == 6 && q_complete.allFinite())
                        {
                            Eigen::VectorXd pose_complete = Eigen::VectorXd::Zero(6);
                            (void)try_compute_tool_pose(q_complete, &pose_complete, "motion_complete_pose");
                            std::cout << "Current tool pose: " << pose_complete.transpose() << std::endl;
                            std::cout << "Current JOINT ANGLE: " << q_complete.transpose() << std::endl;
                        }
                        else
                        {
                            std::cout << "Current JOINT ANGLE: <invalid feedback>" << std::endl;
                        }
                        completion_sent = true;
                        cmd_runsts = false;
                        motion_started = false;
                        tracked_motion_mode = -1;
                        (void)plc_worker.WriteRegisterAsync(1510, completed_mode + 1); // 通知PLC当前运动完成
                        int next_case = -1;
                        if (completed_mode == 10010)
                            next_case = 0;
                        else if (completed_mode == 10020)
                            next_case = 10030;
                        else if (completed_mode == 10030)
                            next_case = 0;
                        if (next_case >= 0)
                        {
                            chained_case_override = next_case;
                            last_mode = -1;
                            std::cout << "[main:auto_chain] " << completed_mode
                                      << " -> " << next_case << std::endl;
                            std::lock_guard<std::mutex> lk(g_ui_st.m);
                            g_ui_st.last_hmi_plc_case = next_case;
                            g_ui_st.last_errno = 0;
                        }
                        // std::cout << "[VISION] success, switch to " << mode + 1 << std::endl;
                        //  if (PLC_server.Write_Single_Coil(1121, 1) == 1) completion_sent = true;
                    }
                    else
                        std::this_thread::sleep_for(std::chrono::milliseconds(10));
                }
                else
                {
                    completion_sent = true;
                    cmd_runsts = false;
                    motion_started = false;
                    tracked_motion_mode = -1;
                }
            }
        }
        // EtherCAT 故障联动（非实时层再检查一次，方便打印）
        const bool fault_now = ec.Has_Fault();
        EtherCATMaster::CommFaultDiagnosis fault_diag{};
        const bool fault_diag_ok = ec.Get_Comm_Fault_Diagnosis(fault_diag);
        const char* fault_cause_text = EtherCATMaster::CommFaultCauseToString(
            fault_diag_ok ? fault_diag.cause : EtherCATMaster::CommFaultCause::unknown);
        if (fault_now)
            fault_hold_ms += 8; // 控制循环 8ms
        else
        {
            fault_hold_ms = 0;
            fault_persistent_latched = false;
            fault_reported_axis = std::numeric_limits<int>::min();
        }

        if (fault_hold_ms >= 200)
        { // 连续 200ms 才当真故障
            const int axis = ec.Last_Fault_Axis();
            const bool motion_related_fault =
                arm.Is_Motion_Active() ||
                arm.Has_Pending_Motion() ||
                (g_rt_jog_cmd.mode.load(std::memory_order_relaxed) != (int)RtJogMode::None);
            if (motion_related_fault)
            {
                if (!fault_persistent_latched || axis != fault_reported_axis)
                {
                    std::cout << "[safety] Fault persistent, axis=" << axis
                              << " cause=" << fault_cause_text
                              << " hw_score=" << (fault_diag_ok ? fault_diag.hw_score : 0u)
                              << " sw_score=" << (fault_diag_ok ? fault_diag.sw_score : 0u)
                              << " -> latch E-STOP (process stays online)\n";
                    fault_reported_axis = axis;
                }
                g_e_stop_latched.store(true, std::memory_order_relaxed);
                fault_persistent_latched = true;
            }
            else
            {
                // Idle persistent fault should block new motion (motion_ready=false) but should
                // not auto-latch e-stop repeatedly.
                if (fault_persistent_latched || axis != fault_reported_axis)
                {
                    std::cout << "[safety] Fault persistent, axis=" << axis
                              << " cause=" << fault_cause_text
                              << " hw_score=" << (fault_diag_ok ? fault_diag.hw_score : 0u)
                              << " sw_score=" << (fault_diag_ok ? fault_diag.sw_score : 0u)
                              << " -> keep process online (idle), motion_not_ready until clear_fault.\n";
                    fault_reported_axis = axis;
                }
                fault_persistent_latched = false;
            }
            fault_hold_ms = 200;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(8));
    }
    std::cout << "init sts..." << ec.Get_init_complete_flag() << "\n";

    // ========== 安全停机时序 ==========
    std::cout << "Stopping...\n";
    q_current = ec.Get_Joint_Angle();
    if (q_current.size() == 6 && q_current.allFinite())
    {
        std::cout << "End joint angle: " << q_current.transpose() << std::endl;
        Eigen::VectorXd pose_end = Eigen::VectorXd::Zero(6);
        if (try_compute_tool_pose(q_current, &pose_end, "shutdown_pose"))
            std::cout << "End Pose: " << pose_end.transpose() << std::endl;
        else
            std::cout << "End Pose: <unavailable>" << std::endl;
    }
    else
    {
        std::cout << "End joint angle: <invalid feedback>" << std::endl;
        std::cout << "End Pose: <unavailable>" << std::endl;
    }
    // 1) 停止规划/控制输出
    arm.Stop_Motion();

    // 2) 请求 EtherCAT 安全失能（保持 PDO 流量，先把驱动从 Operation Enabled 降级）
    // ec->Disable_RT_Streaming();
    ec.Disable_Motor_Safe();

    /* // 3) 等待失能完成（避免先停 PDO 导致驱动 watchdog/fault）
     auto t0 = std::chrono::steady_clock::now();
     while (!ec->Shutdown_Complete())
     {
         if (std::chrono::steady_clock::now() - t0 > std::chrono::seconds(20))
         {
             OutPut_Error_Log("main: shutdown wait timeout (forcing stop).");
             break;
         }
         std::this_thread::sleep_for(std::chrono::milliseconds(10));
     }*/

    // 4) 停止控制线程
    if (ctrl_thread.joinable())
        if (ctrl_thread.joinable())
            ctrl_thread.join();
    if (kb_abort_thread.joinable())
        kb_abort_thread.join();

    // 5) 最后停止 EtherCAT 周期线程并释放主站
    // ec->Stop_Cyclic_Task();
    g_rtlog_enable.store(false, std::memory_order_relaxed);
    std::this_thread::sleep_for(std::chrono::milliseconds(50)); // 等 RT 写入最后几条
    DumpRtLogToCsv(g_rtlog_path);

    std::cout << "The System is exited." << std::endl;
    return 0;
}
