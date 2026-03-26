#include "luminwave_d3c_rgbd.hpp"
#include "ethercat.hpp"
#include "robot/robot_app_motion_facade.hpp"

#include <Eigen/Dense>
#include <opencv2/opencv.hpp>

#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <thread>
#include <algorithm>

namespace fs = std::filesystem;
using RobotArm = robot::RobotAppMotionFacade;
using RobotArmType = robot::RobotArmType;

namespace {

struct CaptureOptions
{
    fs::path output_dir{"handeye_calibration/data"};
    fs::path manifest_csv{};
    std::string sample_id{};
    int max_attempts{40};
    int need_valid_frames{6};
    bool show_help{false};
};

static std::string TimeStamp()
{
    const auto now = std::chrono::system_clock::now();
    const std::time_t t = std::chrono::system_clock::to_time_t(now);
    std::tm local_tm{};
#if defined(_WIN32)
    localtime_s(&local_tm, &t);
#else
    localtime_r(&t, &local_tm);
#endif
    std::ostringstream oss;
    oss << std::put_time(&local_tm, "%Y%m%d_%H%M%S");
    return oss.str();
}

static cv::Mat MakeDepthPreview(const cv::Mat& depth_16u)
{
    if (depth_16u.empty() || depth_16u.type() != CV_16UC1)
        return cv::Mat();

    cv::Mat valid_mask = depth_16u > 0;
    double min_depth = 0.0;
    double max_depth = 0.0;
    cv::minMaxIdx(depth_16u, &min_depth, &max_depth, nullptr, nullptr, valid_mask);

    if (max_depth <= min_depth)
        return cv::Mat::zeros(depth_16u.size(), CV_8UC3);

    cv::Mat depth_8u;
    const double scale = 255.0 / (max_depth - min_depth);
    const double shift = -min_depth * scale;
    depth_16u.convertTo(depth_8u, CV_8U, scale, shift);
    depth_8u.setTo(0, ~valid_mask);

    cv::Mat depth_color;
    cv::applyColorMap(depth_8u, depth_color, cv::COLORMAP_JET);
    depth_color.setTo(cv::Scalar(0, 0, 0), ~valid_mask);
    return depth_color;
}

static std::string CsvEscape(const std::string& text)
{
    if (text.find_first_of(",\"\n") == std::string::npos)
        return text;
    std::string out = "\"";
    for (char ch : text)
    {
        if (ch == '"')
            out += "\"\"";
        else
            out.push_back(ch);
    }
    out.push_back('"');
    return out;
}

static bool EnsureManifestHeader(const fs::path& manifest_path)
{
    if (fs::exists(manifest_path) && fs::file_size(manifest_path) > 0)
        return true;

    std::error_code ec;
    fs::create_directories(manifest_path.parent_path(), ec);
    if (ec)
        return false;

    std::ofstream ofs(manifest_path, std::ios::out);
    if (!ofs.is_open())
        return false;

    ofs << "sample_id,enabled,rgb_path,pose_photo_path,x_mm,y_mm,z_mm,w_deg,p_deg,r_deg,note\n";
    return true;
}

static bool AppendManifestRow(const fs::path& manifest_path,
                              const std::string& sample_id,
                              const fs::path& rgb_path,
                              const fs::path& pose_json_path,
                              const Eigen::VectorXd& tcp_pose)
{
    if (tcp_pose.size() != 6 || !tcp_pose.allFinite())
        return false;

    if (!EnsureManifestHeader(manifest_path))
        return false;

    constexpr double kRadToDeg = 180.0 / 3.14159265358979323846;
    const double x_mm = tcp_pose(0) * 1000.0;
    const double y_mm = tcp_pose(1) * 1000.0;
    const double z_mm = tcp_pose(2) * 1000.0;
    const double w_deg = tcp_pose(3) * kRadToDeg;
    const double p_deg = tcp_pose(4) * kRadToDeg;
    const double r_deg = tcp_pose(5) * kRadToDeg;

    std::ofstream ofs(manifest_path, std::ios::app);
    if (!ofs.is_open())
        return false;

    ofs << CsvEscape(sample_id) << ",1,"
        << CsvEscape(fs::absolute(rgb_path).string()) << ","
        << CsvEscape(fs::absolute(pose_json_path).string()) << ","
        << std::fixed << std::setprecision(6)
        << x_mm << "," << y_mm << "," << z_mm << ","
        << w_deg << "," << p_deg << "," << r_deg << ","
        << "captured_by_camera_capture_once\n";
    return true;
}

static bool GetCurrentRobotPose(Eigen::VectorXd* q_hw_out,
                                Eigen::VectorXd* tcp_pose_out,
                                std::string* error_out)
{
    if (!q_hw_out || !tcp_pose_out)
    {
        if (error_out)
            *error_out = "null output pointer";
        return false;
    }

    auto deg2rad = [](double deg) { return deg * 3.14159265358979323846 / 180.0; };

    const double dt = 0.008;
    Eigen::VectorXd qmax(6), qmin(6), vmax(6), offset(6);
    qmax << deg2rad(175), deg2rad(180), deg2rad(180), deg2rad(360), deg2rad(180), deg2rad(360);
    qmin << -deg2rad(175), -deg2rad(180), -deg2rad(180), -deg2rad(360), -deg2rad(180), -deg2rad(360);
    vmax << 1.75, 1.64, 2.09, 3.576, 3.837, 4.535;
    offset << 0.041289345, -0.591442628, -0.031933062, 0.034033398, 0.005741836, 3.021913259;

    Eigen::VectorXd k_weight(6);
    k_weight << 1.5, 1.5, 1.5, 1.0, 1.0, 1.0;
    Eigen::VectorXd k_a(6);
    k_a << 0.31208, 1.15051, 0.23272, 0, 0, 0;
    Eigen::VectorXd k_d(6);
    k_d << 0.701, 0, 0, 2.06451, 0, 0.17750;

    RobotArm arm(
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

    fs::path urdf_path;
    if (const char* urdf_env = std::getenv("ROBOT_URDF"))
    {
        urdf_path = fs::path(urdf_env);
    }
    else
    {
        urdf_path = fs::current_path() / "include/robot/robot_mdh_limits_fixed_ee.urdf";
    }
    if (!arm.Load_URDF(urdf_path.string(), "tool0"))
    {
        if (error_out)
            *error_out = "Load_URDF failed: " + urdf_path.string();
        return false;
    }
    arm.Set_Joint_Angle_Offset(offset);

    EtherCATMaster ec({
        {MotorOperationMode::cyclic_synchronous_position, -1, 193.6906, 131072, 106283},
        {MotorOperationMode::cyclic_synchronous_position, -1, 192.5985, 131072, -6129175},
        {MotorOperationMode::cyclic_synchronous_position, 1, 185.0494, 131072, -3469661},
        {MotorOperationMode::cyclic_synchronous_position, -1, 158.4800, 131072, 134646},
        {MotorOperationMode::cyclic_synchronous_position, 1, 136.01, 131072, -4353078},
        {MotorOperationMode::cyclic_synchronous_position, 1, 126.0226, 131072, -5796939},
    });

    const auto init_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(30);
    while (!ec.Get_init_complete_flag())
    {
        if (std::chrono::steady_clock::now() > init_deadline)
        {
            if (error_out)
                *error_out = "EtherCAT init timeout (30s)";
            return false;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(200));
    }

    Eigen::VectorXd q_hw = Eigen::VectorXd::Zero(6);
    for (int i = 0; i < 80; ++i)
    {
        q_hw = ec.Get_Joint_Angle();
        if (q_hw.size() == 6 && q_hw.allFinite())
            break;
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
    if (q_hw.size() != 6 || !q_hw.allFinite())
    {
        if (error_out)
            *error_out = "failed to read valid joint feedback";
        return false;
    }

    const Eigen::VectorXd tcp_pose = arm.Where_Is_Tool(q_hw);
    if (tcp_pose.size() != 6 || !tcp_pose.allFinite())
    {
        if (error_out)
            *error_out = "FK returned invalid TCP pose";
        return false;
    }

    *q_hw_out = q_hw;
    *tcp_pose_out = tcp_pose;
    return true;
}

static bool ParseArgs(int argc, char** argv, CaptureOptions* out_opt)
{
    if (!out_opt)
        return false;
    CaptureOptions opt;
    for (int i = 1; i < argc; ++i)
    {
        const std::string arg = argv[i];
        if (arg == "--output-dir" && i + 1 < argc)
        {
            opt.output_dir = fs::path(argv[++i]);
        }
        else if (arg == "--manifest" && i + 1 < argc)
        {
            opt.manifest_csv = fs::path(argv[++i]);
        }
        else if (arg == "--sample-id" && i + 1 < argc)
        {
            opt.sample_id = argv[++i];
        }
        else if (arg == "--max-attempts" && i + 1 < argc)
        {
            opt.max_attempts = std::max(1, std::stoi(argv[++i]));
        }
        else if (arg == "--need-valid-frames" && i + 1 < argc)
        {
            opt.need_valid_frames = std::max(1, std::stoi(argv[++i]));
        }
        else if (arg == "--help" || arg == "-h")
        {
            std::cout
                << "Usage: camera_capture_once [options]\n"
                << "  --output-dir <dir>         default: handeye_calibration/data\n"
                << "  --manifest <csv>           append row to hand-eye manifest csv\n"
                << "  --sample-id <id>           optional sample id used in manifest and filenames\n"
                << "  --max-attempts <n>         default: 40\n"
                << "  --need-valid-frames <n>    default: 6\n";
            opt.show_help = true;
            *out_opt = opt;
            return true;
        }
        else
        {
            std::cerr << "Unknown argument: " << arg << std::endl;
            return false;
        }
    }
    *out_opt = opt;
    return true;
}

} // namespace

int main(int argc, char** argv)
{
    CaptureOptions opt;
    if (!ParseArgs(argc, argv, &opt))
        return 1;
    if (opt.show_help)
        return 0;

    const std::string ts = TimeStamp();
    const std::string stem = opt.sample_id.empty() ? ts : (opt.sample_id + "_" + ts);

    const fs::path rgb_dir = opt.output_dir / "rgb";
    const fs::path depth_dir = opt.output_dir / "depth16";
    const fs::path depth_preview_dir = opt.output_dir / "depth_preview";
    const fs::path pose_dir = opt.output_dir / "pose";

    std::error_code ec;
    fs::create_directories(rgb_dir, ec);
    fs::create_directories(depth_dir, ec);
    fs::create_directories(depth_preview_dir, ec);
    fs::create_directories(pose_dir, ec);
    if (ec)
    {
        std::cerr << "Failed to create output directories under: " << opt.output_dir
                  << ", reason: " << ec.message() << std::endl;
        return 1;
    }

    LuminWaveD3CRGBD camera;
    cv::Mat rgb, depth;
    cv::Mat last_rgb, last_depth;
    int valid_frames = 0;
    for (int i = 0; i < opt.max_attempts; ++i)
    {
        camera.Get_Image(rgb, depth);
        if (!rgb.empty() && !depth.empty())
        {
            last_rgb = rgb.clone();
            last_depth = depth.clone();
            ++valid_frames;
            if (valid_frames >= opt.need_valid_frames)
                break;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
    if (last_rgb.empty() || last_depth.empty())
    {
        std::cerr << "Failed to capture valid RGB/depth frame." << std::endl;
        return 1;
    }

    Eigen::VectorXd q_hw;
    Eigen::VectorXd tcp_pose;
    std::string pose_error;
    if (!GetCurrentRobotPose(&q_hw, &tcp_pose, &pose_error))
    {
        std::cerr << "Failed to read robot pose: " << pose_error << std::endl;
        return 1;
    }

    const fs::path rgb_file = rgb_dir / ("rgb_" + stem + ".png");
    const fs::path depth_file = depth_dir / ("depth16_" + stem + ".png");
    const fs::path depth_preview_file = depth_preview_dir / ("depth_preview_" + stem + ".png");
    const fs::path pose_file = pose_dir / ("pose_" + stem + ".json");

    const bool ok_rgb = cv::imwrite(rgb_file.string(), last_rgb);
    const bool ok_depth = cv::imwrite(depth_file.string(), last_depth);
    const cv::Mat depth_preview = MakeDepthPreview(last_depth);
    const bool ok_preview = !depth_preview.empty() && cv::imwrite(depth_preview_file.string(), depth_preview);
    if (!ok_rgb || !ok_depth || !ok_preview)
    {
        std::cerr << "Failed to save one or more image files." << std::endl;
        return 1;
    }

    constexpr double kRadToDeg = 180.0 / 3.14159265358979323846;
    std::ofstream pose_json(pose_file);
    if (!pose_json.is_open())
    {
        std::cerr << "Failed to write pose json: " << pose_file << std::endl;
        return 1;
    }
    pose_json << "{\n";
    pose_json << "  \"timestamp\": \"" << ts << "\",\n";
    pose_json << "  \"q_hw_rad\": [";
    for (int i = 0; i < 6; ++i)
        pose_json << q_hw(i) << (i == 5 ? "" : ", ");
    pose_json << "],\n";
    pose_json << "  \"tool_pose_xyzrpy_rad\": [";
    for (int i = 0; i < 6; ++i)
        pose_json << tcp_pose(i) << (i == 5 ? "" : ", ");
    pose_json << "],\n";
    pose_json << "  \"tool_pose_xyzrpy_deg\": [";
    for (int i = 0; i < 3; ++i)
        pose_json << tcp_pose(i) << ", ";
    for (int i = 3; i < 6; ++i)
        pose_json << (tcp_pose(i) * kRadToDeg) << (i == 5 ? "" : ", ");
    pose_json << "],\n";
    pose_json << "  \"tool_pose_xyzwpr_mmdeg\": {\n";
    pose_json << "    \"x_mm\": " << (tcp_pose(0) * 1000.0) << ",\n";
    pose_json << "    \"y_mm\": " << (tcp_pose(1) * 1000.0) << ",\n";
    pose_json << "    \"z_mm\": " << (tcp_pose(2) * 1000.0) << ",\n";
    pose_json << "    \"w_deg\": " << (tcp_pose(3) * kRadToDeg) << ",\n";
    pose_json << "    \"p_deg\": " << (tcp_pose(4) * kRadToDeg) << ",\n";
    pose_json << "    \"r_deg\": " << (tcp_pose(5) * kRadToDeg) << "\n";
    pose_json << "  }\n";
    pose_json << "}\n";
    pose_json.close();

    if (!opt.manifest_csv.empty())
    {
        const std::string manifest_sid = opt.sample_id.empty() ? ts : opt.sample_id;
        if (!AppendManifestRow(opt.manifest_csv, manifest_sid, rgb_file, pose_file, tcp_pose))
        {
            std::cerr << "Failed to append manifest row: " << opt.manifest_csv << std::endl;
            return 1;
        }
    }

    std::cout << "Capture success." << std::endl;
    std::cout << "RGB          : " << fs::absolute(rgb_file) << std::endl;
    std::cout << "Depth (16bit): " << fs::absolute(depth_file) << std::endl;
    std::cout << "Depth preview: " << fs::absolute(depth_preview_file) << std::endl;
    std::cout << "Pose JSON    : " << fs::absolute(pose_file) << std::endl;
    if (!opt.manifest_csv.empty())
        std::cout << "Manifest CSV : " << fs::absolute(opt.manifest_csv) << std::endl;
    std::cout << "q_hw(rad)    : " << q_hw.transpose() << std::endl;
    std::cout << "tool pose    : " << tcp_pose.transpose() << " (xyz[m], rpy[rad])" << std::endl;

    return 0;
}
