#include "robot/robot_app_motion_facade.hpp"

#include <Eigen/Dense>

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

namespace fs = std::filesystem;
using RobotArm = robot::RobotAppMotionFacade;
using RobotArmType = robot::RobotArmType;

namespace {

struct Args {
    fs::path input_csv;
    fs::path output_csv;
    fs::path urdf_path;
    bool show_help{false};
};

double Deg2Rad(double deg) {
    return deg * 3.14159265358979323846 / 180.0;
}

bool ParseEnvVector6(const char* env_name, Eigen::VectorXd* out) {
    if (out == nullptr) return false;
    const char* s = std::getenv(env_name);
    if (!s || !*s) return false;

    std::string str(s);
    for (char& ch : str) {
        if (ch == ',' || ch == ';') ch = ' ';
        if (ch == '[' || ch == ']' || ch == '(' || ch == ')' || ch == '{' || ch == '}') ch = ' ';
    }

    std::stringstream ss(str);
    Eigen::VectorXd v(6);
    for (int i = 0; i < 6; ++i) {
        if (!(ss >> v[i])) return false;
    }
    if (!v.allFinite()) return false;
    *out = v;
    return true;
}

bool InferJointSignFromUrdfAxis(const std::string& urdf_path,
                                Eigen::VectorXd* out,
                                std::string* error = nullptr) {
    if (out == nullptr) {
        if (error) *error = "InferJointSignFromUrdfAxis output pointer is null.";
        return false;
    }
    std::ifstream ifs(urdf_path);
    if (!ifs.is_open()) {
        if (error) *error = "cannot open urdf: " + urdf_path;
        return false;
    }
    std::string xml((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
    if (xml.empty()) {
        if (error) *error = "urdf is empty: " + urdf_path;
        return false;
    }

    Eigen::VectorXd sign = Eigen::VectorXd::Ones(6);
    for (int i = 0; i < 6; ++i) {
        const std::string joint_name = "joint" + std::to_string(i + 1);
        const std::string name_token = "name=\"" + joint_name + "\"";
        const std::size_t name_pos = xml.find(name_token);
        if (name_pos == std::string::npos) {
            if (error) *error = "joint block not found in urdf: " + joint_name;
            return false;
        }
        const std::size_t joint_open = xml.rfind("<joint", name_pos);
        const std::size_t joint_close = xml.find("</joint>", name_pos);
        if (joint_open == std::string::npos || joint_close == std::string::npos || joint_close <= joint_open) {
            if (error) *error = "joint block parse failed in urdf: " + joint_name;
            return false;
        }
        const std::string joint_block =
            xml.substr(joint_open, (joint_close + std::strlen("</joint>")) - joint_open);

        const std::size_t axis_tag = joint_block.find("<axis");
        if (axis_tag == std::string::npos) {
            sign[i] = 1.0;
            continue;
        }
        const std::size_t xyz_key = joint_block.find("xyz", axis_tag);
        const std::size_t eq_pos =
            (xyz_key == std::string::npos) ? std::string::npos : joint_block.find('=', xyz_key);
        const std::size_t quote_l =
            (eq_pos == std::string::npos) ? std::string::npos : joint_block.find('"', eq_pos);
        const std::size_t quote_r =
            (quote_l == std::string::npos) ? std::string::npos : joint_block.find('"', quote_l + 1);
        if (xyz_key == std::string::npos || eq_pos == std::string::npos ||
            quote_l == std::string::npos || quote_r == std::string::npos || quote_r <= quote_l + 1) {
            if (error) *error = "axis xyz parse failed for " + joint_name;
            return false;
        }
        std::string axis_str = joint_block.substr(quote_l + 1, quote_r - quote_l - 1);
        for (char& ch : axis_str) {
            if (ch == ',' || ch == ';') ch = ' ';
        }
        std::stringstream ss(axis_str);
        Eigen::Vector3d axis = Eigen::Vector3d::Zero();
        if (!(ss >> axis[0] >> axis[1] >> axis[2])) {
            if (error) *error = "failed to parse axis xyz for " + joint_name + ": " + axis_str;
            return false;
        }
        int dom_axis = 0;
        const double dom_abs = axis.cwiseAbs().maxCoeff(&dom_axis);
        if (!(dom_abs > 1e-6) || !std::isfinite(dom_abs)) {
            if (error) *error = "axis too small for " + joint_name + ": " + axis_str;
            return false;
        }
        sign[i] = (axis[dom_axis] >= 0.0) ? 1.0 : -1.0;
    }
    *out = sign;
    return true;
}

void PrintUsage() {
    std::cout
        << "Usage: rt_csv_fk_export --input <rt_csv> --output <tcp_csv> [--urdf <urdf_path>]\n"
        << "  Export TCP pose traces from RT joint CSV using project FK + joint offset.\n";
}

bool ParseArgs(int argc, char** argv, Args* out) {
    if (out == nullptr) return false;
    Args args;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--input" && i + 1 < argc) {
            args.input_csv = fs::path(argv[++i]);
        } else if (arg == "--output" && i + 1 < argc) {
            args.output_csv = fs::path(argv[++i]);
        } else if (arg == "--urdf" && i + 1 < argc) {
            args.urdf_path = fs::path(argv[++i]);
        } else if (arg == "--help" || arg == "-h") {
            args.show_help = true;
        } else {
            std::cerr << "Unknown argument: " << arg << "\n";
            return false;
        }
    }
    if (!args.show_help) {
        if (args.input_csv.empty() || args.output_csv.empty()) {
            std::cerr << "Missing required --input/--output.\n";
            return false;
        }
    }
    *out = args;
    return true;
}

std::string Trim(const std::string& s) {
    const auto begin = s.find_first_not_of(" \t\r\n");
    if (begin == std::string::npos) return std::string();
    const auto end = s.find_last_not_of(" \t\r\n");
    return s.substr(begin, end - begin + 1);
}

bool TryParseDouble(const std::string& text, double* out) {
    if (out == nullptr) return false;
    const std::string t = Trim(text);
    if (t.empty()) return false;
    try {
        size_t idx = 0;
        const double v = std::stod(t, &idx);
        if (idx != t.size()) return false;
        *out = v;
        return true;
    } catch (...) {
        return false;
    }
}

std::vector<std::string> SplitCsvSimple(const std::string& line) {
    std::vector<std::string> cells;
    std::stringstream ss(line);
    std::string token;
    while (std::getline(ss, token, ',')) {
        cells.push_back(token);
    }
    // Preserve trailing empty field.
    if (!line.empty() && line.back() == ',') cells.emplace_back();
    return cells;
}

int ColumnIndex(const std::unordered_map<std::string, int>& col_map, const std::string& name) {
    const auto it = col_map.find(name);
    return (it == col_map.end()) ? -1 : it->second;
}

Eigen::VectorXd ReadJoint6(const std::vector<std::string>& cells, const std::array<int, 6>& cols) {
    Eigen::VectorXd q = Eigen::VectorXd::Constant(6, std::numeric_limits<double>::quiet_NaN());
    for (int i = 0; i < 6; ++i) {
        const int col = cols[static_cast<std::size_t>(i)];
        if (col < 0 || col >= static_cast<int>(cells.size())) return q;
        double v = 0.0;
        if (!TryParseDouble(cells[static_cast<std::size_t>(col)], &v) || !std::isfinite(v)) return q;
        q[i] = v;
    }
    return q;
}

Eigen::VectorXd ComputeTcpPoseSafe(RobotArm& arm, const Eigen::VectorXd& q_hw) {
    Eigen::VectorXd pose = Eigen::VectorXd::Constant(6, std::numeric_limits<double>::quiet_NaN());
    if (q_hw.size() != 6 || !q_hw.allFinite()) return pose;
    try {
        const Eigen::VectorXd p = arm.Where_Is_Tool(q_hw);
        if (p.size() == 6 && p.allFinite()) pose = p;
    } catch (...) {
        // Keep NaN pose on failure.
    }
    return pose;
}

void WriteVec6(std::ostream& os, const Eigen::VectorXd& v) {
    for (int i = 0; i < 6; ++i) {
        os << "," << ((v.size() == 6) ? v[i] : std::numeric_limits<double>::quiet_NaN());
    }
}

void WriteArray6(std::ostream& os, const std::array<double, 6>& v) {
    for (int i = 0; i < 6; ++i) os << "," << v[static_cast<std::size_t>(i)];
}

std::unique_ptr<RobotArm> BuildOfflineArm(const fs::path& urdf_override, std::string* error) {

    const double dt = 0.008;
    Eigen::VectorXd qmax(6), qmin(6), vmax(6), amax(6), jmax(6), offset(6);
    qmax << Deg2Rad(175), Deg2Rad(180), Deg2Rad(180), Deg2Rad(360), Deg2Rad(180), Deg2Rad(360);
    qmin << -Deg2Rad(175), -Deg2Rad(180), -Deg2Rad(180), -Deg2Rad(360), -Deg2Rad(180), -Deg2Rad(360);
    vmax << 1.75, 1.64, 2.09, 3.576, 3.837, 4.535;
    amax << 5, 5, 5, 20, 20, 20;
    jmax << 40, 40, 40, 80, 80, 80;
    offset << -0.041136400, 0.979458327, -0.031991300, -0.034044000, -0.005735440, -3.021910000;
    Eigen::VectorXd joint_sign = Eigen::VectorXd::Ones(6);

    Eigen::VectorXd k_weight(6), k_a(6), k_d(6);
    k_weight << 1.5, 1.5, 1.5, 1.0, 1.0, 1.0;
    k_a << 0.31208, 1.15051, 0.23272, 0, 0, 0;
    k_d << 0.701, 0, 0, 2.06451, 0, 0.17750;

    auto arm = std::make_unique<RobotArm>(
        RobotArmType::intersect_6R,
        RotationRepresentationType::fixed_angle_xyz,
        dt,
        k_weight,
        k_a,
        k_d,
        qmax,
        qmin,
        vmax,
        Eigen::Matrix4d::Identity(),
        Eigen::Matrix4d::Identity());

    const Eigen::VectorXd vmax_cmd = vmax * 0.5;
    const Eigen::VectorXd amax_cmd = amax * 0.8;
    const Eigen::VectorXd jmax_cmd = jmax * 0.9;
    arm->Set_Joint_Speed_Limit(vmax_cmd * 0.2);
    arm->Set_Joint_Accel_Limit(amax_cmd * 0.5);
    arm->Set_Joint_Jerk_Limit(jmax_cmd * 0.5);

    if (!urdf_override.empty()) {
        std::cerr << "[rt_csv_fk_export] --urdf ignored: fixed to project include/robot.\n";
    } else if (const char* urdf_env = std::getenv("ROBOT_URDF"); urdf_env && *urdf_env) {
        std::cerr << "[rt_csv_fk_export] ROBOT_URDF ignored: fixed to project include/robot.\n";
    }
    const fs::path urdf_path = fs::path(robot::DefaultProjectUrdfPath());
    if (!fs::exists(urdf_path)) {
        if (error) *error = "Project URDF not found: " + urdf_path.string();
        return nullptr;
    }
    Eigen::VectorXd env_sign(6);
    if (ParseEnvVector6("ROBOT_JOINT_SIGN", &env_sign)) {
        for (int i = 0; i < 6; ++i) {
            if (!std::isfinite(env_sign[i]) || std::abs(env_sign[i]) < 0.5) {
                if (error) *error = "ROBOT_JOINT_SIGN invalid.";
                return nullptr;
            }
            joint_sign[i] = (env_sign[i] >= 0.0) ? 1.0 : -1.0;
        }
    } else if (const char* auto_sign_env = std::getenv("ROBOT_JOINT_SIGN_AUTO_FROM_URDF");
               auto_sign_env && *auto_sign_env &&
               (!std::strcmp(auto_sign_env, "1") ||
                !std::strcmp(auto_sign_env, "true") ||
                !std::strcmp(auto_sign_env, "TRUE") ||
                !std::strcmp(auto_sign_env, "yes") ||
                !std::strcmp(auto_sign_env, "YES"))) {
        std::string infer_error;
        if (!InferJointSignFromUrdfAxis(urdf_path.string(), &joint_sign, &infer_error)) {
            if (error) *error = "URDF sign infer failed: " + infer_error;
            return nullptr;
        }
    } else {
        // Default: keep +1 signs unless explicitly configured.
        joint_sign = Eigen::VectorXd::Ones(6);
    }
    if (!arm->Load_URDF(urdf_path.string(), "tool0")) {
        if (error) *error = "Load_URDF failed: " + urdf_path.string();
        return nullptr;
    }
    arm->Set_Joint_Angle_Offset(offset);
    arm->Set_Joint_Angle_Sign(joint_sign);
    return arm;
}

}  // namespace

int main(int argc, char** argv) {
    Args args;
    if (!ParseArgs(argc, argv, &args)) {
        PrintUsage();
        return 1;
    }
    if (args.show_help) {
        PrintUsage();
        return 0;
    }

    std::ifstream ifs(args.input_csv);
    if (!ifs.is_open()) {
        std::cerr << "Failed to open input CSV: " << args.input_csv << "\n";
        return 1;
    }

    std::error_code ec;
    fs::create_directories(args.output_csv.parent_path(), ec);
    std::ofstream ofs(args.output_csv);
    if (!ofs.is_open()) {
        std::cerr << "Failed to open output CSV: " << args.output_csv << "\n";
        return 1;
    }

    std::string arm_error;
    std::unique_ptr<RobotArm> arm = BuildOfflineArm(args.urdf_path, &arm_error);
    if (!arm) {
        std::cerr << "BuildOfflineArm failed: " << arm_error << "\n";
        return 1;
    }

    std::string header_line;
    if (!std::getline(ifs, header_line)) {
        std::cerr << "Input CSV is empty: " << args.input_csv << "\n";
        return 1;
    }
    const std::vector<std::string> headers = SplitCsvSimple(header_line);
    std::unordered_map<std::string, int> col_map;
    for (int i = 0; i < static_cast<int>(headers.size()); ++i) {
        col_map.emplace(Trim(headers[static_cast<std::size_t>(i)]), i);
    }

    std::array<int, 6> q_meas_cols{};
    std::array<int, 6> q_send_cols{};
    std::array<int, 6> q_plan_cols{};
    std::array<int, 6> dq_out_cols{};
    for (int i = 0; i < 6; ++i) {
        q_meas_cols[static_cast<std::size_t>(i)] = ColumnIndex(col_map, "q_meas" + std::to_string(i));
        q_send_cols[static_cast<std::size_t>(i)] = ColumnIndex(col_map, "q_send" + std::to_string(i));
        q_plan_cols[static_cast<std::size_t>(i)] = ColumnIndex(col_map, "q_plan" + std::to_string(i));
        dq_out_cols[static_cast<std::size_t>(i)] = ColumnIndex(col_map, "dq_out" + std::to_string(i));
    }
    const int t_col = ColumnIndex(col_map, "t");
    const int motion_active_col = ColumnIndex(col_map, "motion_active");
    const int err_inf_col = ColumnIndex(col_map, "err_inf");
    if (t_col < 0 || q_meas_cols[0] < 0) {
        std::cerr << "Input CSV missing required columns: t/q_meas*\n";
        return 1;
    }

    ofs << std::setprecision(12) << std::fixed;
    ofs << "t,motion_active,err_inf";
    for (int i = 0; i < 6; ++i) ofs << ",q_meas" << i;
    for (int i = 0; i < 6; ++i) ofs << ",q_send" << i;
    for (int i = 0; i < 6; ++i) ofs << ",q_plan" << i;
    for (int i = 0; i < 6; ++i) ofs << ",pose_meas" << i;
    for (int i = 0; i < 6; ++i) ofs << ",pose_send" << i;
    for (int i = 0; i < 6; ++i) ofs << ",pose_plan" << i;
    for (int i = 0; i < 6; ++i) ofs << ",dq_out" << i;
    ofs << "\n";

    std::size_t rows = 0;
    std::size_t active_rows = 0;
    std::string line;
    while (std::getline(ifs, line)) {
        if (line.empty()) continue;
        const std::vector<std::string> cells = SplitCsvSimple(line);

        double t = std::numeric_limits<double>::quiet_NaN();
        if (t_col >= 0 && t_col < static_cast<int>(cells.size())) {
            (void)TryParseDouble(cells[static_cast<std::size_t>(t_col)], &t);
        }
        double motion_active = 0.0;
        if (motion_active_col >= 0 && motion_active_col < static_cast<int>(cells.size())) {
            (void)TryParseDouble(cells[static_cast<std::size_t>(motion_active_col)], &motion_active);
        }
        double err_inf = std::numeric_limits<double>::quiet_NaN();
        if (err_inf_col >= 0 && err_inf_col < static_cast<int>(cells.size())) {
            (void)TryParseDouble(cells[static_cast<std::size_t>(err_inf_col)], &err_inf);
        }

        const Eigen::VectorXd q_meas = ReadJoint6(cells, q_meas_cols);
        const Eigen::VectorXd q_send = ReadJoint6(cells, q_send_cols);
        const Eigen::VectorXd q_plan = ReadJoint6(cells, q_plan_cols);

        const Eigen::VectorXd pose_meas = ComputeTcpPoseSafe(*arm, q_meas);
        const Eigen::VectorXd pose_send = ComputeTcpPoseSafe(*arm, q_send);
        const Eigen::VectorXd pose_plan = ComputeTcpPoseSafe(*arm, q_plan);

        std::array<double, 6> dq_out{};
        for (int i = 0; i < 6; ++i) {
            double v = std::numeric_limits<double>::quiet_NaN();
            const int col = dq_out_cols[static_cast<std::size_t>(i)];
            if (col >= 0 && col < static_cast<int>(cells.size())) {
                (void)TryParseDouble(cells[static_cast<std::size_t>(col)], &v);
            }
            dq_out[static_cast<std::size_t>(i)] = v;
        }

        ofs << t << "," << motion_active << "," << err_inf;
        WriteVec6(ofs, q_meas);
        WriteVec6(ofs, q_send);
        WriteVec6(ofs, q_plan);
        WriteVec6(ofs, pose_meas);
        WriteVec6(ofs, pose_send);
        WriteVec6(ofs, pose_plan);
        WriteArray6(ofs, dq_out);
        ofs << "\n";

        ++rows;
        if (motion_active > 0.5) ++active_rows;
    }

    std::cout << "[rt_csv_fk_export] input=" << args.input_csv
              << " output=" << args.output_csv
              << " rows=" << rows
              << " active_rows=" << active_rows
              << "\n";
    return 0;
}
