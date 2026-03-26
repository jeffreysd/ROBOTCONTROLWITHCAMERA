#include "robot/application_defaults.hpp"

#include <filesystem>
#include <cstdlib>
#include <fstream>
#include <sstream>

namespace robot {

RobotControlSystemConfig MakeDefaultRobotControlSystemConfig(const std::string& urdf_path) {
    RobotControlSystemConfig cfg;
    cfg.rotation_representation = RotationRepresentationType::fixed_angle_xyz;
    cfg.robot_model.urdf_path = urdf_path;
    cfg.robot_model.tool_frame = "tool0";
    cfg.robot_model.tcp_frame.clear();
    cfg.robot_model.tool0_to_tcp = pinocchio::SE3::Identity();

    cfg.joint_offset_rad = Eigen::VectorXd::Zero(6);
    cfg.joint_sign = Eigen::VectorXd::Ones(6);
    cfg.joint_limits.q_min = Eigen::VectorXd(6);
    cfg.joint_limits.q_max = Eigen::VectorXd(6);
    cfg.joint_limits.v_max = Eigen::VectorXd(6);
    cfg.joint_limits.a_max = Eigen::VectorXd(6);
    cfg.joint_limits.j_max = Eigen::VectorXd(6);

    const double deg = 3.14159265358979323846 / 180.0;
    cfg.joint_limits.q_max[0] = 175.0 * deg; cfg.joint_limits.q_max[1] = 180.0 * deg; cfg.joint_limits.q_max[2] = 180.0 * deg;
    cfg.joint_limits.q_max[3] = 360.0 * deg; cfg.joint_limits.q_max[4] = 180.0 * deg; cfg.joint_limits.q_max[5] = 360.0 * deg;
    cfg.joint_limits.q_min[0] = -175.0 * deg; cfg.joint_limits.q_min[1] = -180.0 * deg; cfg.joint_limits.q_min[2] = -180.0 * deg;
    cfg.joint_limits.q_min[3] = -360.0 * deg; cfg.joint_limits.q_min[4] = -180.0 * deg; cfg.joint_limits.q_min[5] = -360.0 * deg;
    cfg.joint_limits.v_max[0] = 1.75; cfg.joint_limits.v_max[1] = 1.64; cfg.joint_limits.v_max[2] = 2.09;
    cfg.joint_limits.v_max[3] = 3.576; cfg.joint_limits.v_max[4] = 3.837; cfg.joint_limits.v_max[5] = 4.535;
    cfg.joint_limits.a_max[0] = 10.0; cfg.joint_limits.a_max[1] = 10.0; cfg.joint_limits.a_max[2] = 10.0;
    cfg.joint_limits.a_max[3] = 20.0; cfg.joint_limits.a_max[4] = 20.0; cfg.joint_limits.a_max[5] = 20.0;
    cfg.joint_limits.j_max[0] = 40.0; cfg.joint_limits.j_max[1] = 40.0; cfg.joint_limits.j_max[2] = 40.0;
    cfg.joint_limits.j_max[3] = 80.0; cfg.joint_limits.j_max[4] = 80.0; cfg.joint_limits.j_max[5] = 80.0;

    cfg.escape_cfg = SingularityEscapePlannerConfig();
    cfg.escape_cfg.sigma_full_trigger = 8e-2;
    cfg.escape_cfg.sigma_pos_trigger = 6e-2;
    cfg.escape_cfg.sigma_full_target = 1.2e-1;
    cfg.escape_cfg.min_improvement_abs = 3e-3;
    cfg.escape_cfg.min_improvement_ratio = 1.08;
    cfg.escape_cfg.max_position_drift_m = 3.5e-1;
    cfg.escape_cfg.max_rotation_drift_rad = 1.2;
    cfg.escape_cfg.max_candidates = 160;
    cfg.escape_cfg.base_step_rad = 4e-2;
    cfg.escape_cfg.max_step_rad = 1.2;
    cfg.escape_cfg.allow_fallback_without_escape = false;
    cfg.line_cfg = CartesianLinePlannerConfig();
    cfg.line_cfg.mode = CartesianLineTaskMode::Rigid6D;
    cfg.line_cfg.max_subdivide_depth = 6;
    cfg.line_cfg.max_seed_candidates = 10;
    cfg.line_cfg.seed_perturbation_rad = 0.12;
    cfg.line_cfg.max_planning_time_ms = 2500.0;
    cfg.line_cfg.path_pos_tolerance_m = 2e-3;
    // Keep path-orientation tolerance looser than final-pose tolerance to avoid
    // translation-only false rejects near Euler branch regions.
    cfg.line_cfg.path_rot_tolerance_rad = 1e-2;
    cfg.time_cfg = TimeParameterizerConfig();
    cfg.time_cfg.allow_backend_recovery = true;
    cfg.movel_line_semantics = MoveLLineSemanticsConfig();
    cfg.executor_cfg = MotionExecutorConfig();
    return cfg;
}

QHw MakeDefaultBentHomeQHw() {
    Eigen::VectorXd q(6);
    q[0] = 0.0; q[1] = -0.8; q[2] = -1.2; q[3] = 0.0; q[4] = 1.57; q[5] = 0.0;
    return QHw(std::move(q));
}

std::vector<QHw> MakeIndustrialPrepPoseLibraryQHw() {
    std::vector<QHw> out;

    {
        Eigen::VectorXd q(6);
        q << 0.0, -0.8, -1.2, 0.0, 1.57, 0.0;
        out.emplace_back(std::move(q));
    }
    {
        Eigen::VectorXd q(6);
        q << 0.35, -0.95, -1.05, 0.10, 1.35, 0.20;
        out.emplace_back(std::move(q));
    }
    {
        Eigen::VectorXd q(6);
        q << -0.35, -0.95, -1.05, -0.10, 1.35, -0.20;
        out.emplace_back(std::move(q));
    }
    {
        Eigen::VectorXd q(6);
        q << 0.55, -1.15, -0.85, 0.00, 1.10, 0.35;
        out.emplace_back(std::move(q));
    }
    {
        Eigen::VectorXd q(6);
        q << -0.55, -1.15, -0.85, 0.00, 1.10, -0.35;
        out.emplace_back(std::move(q));
    }

    return out;
}

std::string DefaultProjectUrdfPath() {
    const std::filesystem::path project_root =
        std::filesystem::path(__FILE__).parent_path().parent_path().parent_path();
    return (project_root / "include" / "robot" / "robot_mdh_limits_fixed_ee.urdf").string();
}

std::string DefaultIndustrialPrepPoseLibraryPath() {
    const char* env_dir = std::getenv("ROBOT_OUTPUT_DIR");
    std::filesystem::path out_dir = (env_dir && *env_dir)
        ? std::filesystem::path(env_dir)
        : (std::filesystem::path(__FILE__).parent_path().parent_path().parent_path() /
           "runtime_records" / "test_outputs");
    std::error_code ec;
    std::filesystem::create_directories(out_dir, ec);
    return (out_dir / "industrial_prep_pose_library.csv").string();
}

bool LoadIndustrialPrepPoseLibraryQHw(const std::string& path,
                                      std::vector<QHw>* out,
                                      std::string* error) {
    if (out == nullptr) {
        if (error) *error = "LoadIndustrialPrepPoseLibraryQHw output pointer is null.";
        return false;
    }
    out->clear();

    std::ifstream ifs(path);
    if (!ifs.is_open()) {
        if (error) *error = "Failed to open prep pose library: " + path;
        return false;
    }

    std::string line;
    while (std::getline(ifs, line)) {
        if (line.empty() || line[0] == '#') {
            continue;
        }
        std::stringstream ss(line);
        std::string field;
        Eigen::VectorXd q(6);
        int idx = 0;
        while (idx < 6 && std::getline(ss, field, ',')) {
            try {
                q[idx] = std::stod(field);
            } catch (...) {
                if (error) *error = "Invalid numeric field in prep pose library: " + line;
                out->clear();
                return false;
            }
            ++idx;
        }
        if (idx != 6 || !q.allFinite()) {
            if (error) *error = "Invalid prep pose row (need 6 joint values): " + line;
            out->clear();
            return false;
        }
        out->push_back(QHw(q));
    }

    if (out->empty()) {
        if (error) *error = "Prep pose library is empty: " + path;
        return false;
    }
    return true;
}

}  // namespace robot
