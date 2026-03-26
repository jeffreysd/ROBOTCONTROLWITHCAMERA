#include "robot/application_defaults.hpp"

#include <Eigen/Dense>
#include <pinocchio/algorithm/frames.hpp>
#include <pinocchio/algorithm/jacobian.hpp>
#include <pinocchio/algorithm/kinematics.hpp>
#include <pinocchio/parsers/urdf.hpp>
#include <pinocchio/spatial/se3.hpp>

#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <random>
#include <string>
#include <vector>

namespace {

struct Candidate {
    Eigen::VectorXd q;
    Eigen::Vector3d p{Eigen::Vector3d::Zero()};
    double sigma_full{0.0};
    double sigma_pos{0.0};
    double q_margin{0.0};
    double score{0.0};
    int bin_x{0};
    int bin_y{0};
    int bin_z{0};
};

double MinMarginToLimits(const Eigen::VectorXd& q,
                         const Eigen::VectorXd& qmin,
                         const Eigen::VectorXd& qmax) {
    double margin = std::numeric_limits<double>::infinity();
    for (int i = 0; i < q.size(); ++i) {
        margin = std::min(margin, std::min(q[i] - qmin[i], qmax[i] - q[i]));
    }
    return margin;
}

void ComputeSigma(const Eigen::MatrixXd& J,
                  double rot_eq_len,
                  double* sigma_full,
                  double* sigma_pos) {
    Eigen::MatrixXd J_full = J;
    J_full.bottomRows(3) *= rot_eq_len;
    Eigen::JacobiSVD<Eigen::MatrixXd> svd_full(J_full, Eigen::ComputeThinU | Eigen::ComputeThinV);
    Eigen::JacobiSVD<Eigen::MatrixXd> svd_pos(J.topRows(3), Eigen::ComputeThinU | Eigen::ComputeThinV);
    *sigma_full = (svd_full.singularValues().size() > 0) ? svd_full.singularValues().minCoeff() : 0.0;
    *sigma_pos = (svd_pos.singularValues().size() > 0) ? svd_pos.singularValues().minCoeff() : 0.0;
}

int BinIndex(double v, double lo, double hi, int bins) {
    if (!(hi > lo) || bins <= 1) {
        return 0;
    }
    const double t = std::max(0.0, std::min(0.999999, (v - lo) / (hi - lo)));
    return std::min(bins - 1, std::max(0, static_cast<int>(t * bins)));
}

}  // namespace

int main(int argc, char** argv) {
    if (argc >= 2) {
        std::cerr << "[prep_pose_library_generator] argv urdf ignored: fixed to project include/robot.\n";
    }
    if (const char* urdf_env = std::getenv("ROBOT_URDF"); urdf_env && *urdf_env) {
        std::cerr << "[prep_pose_library_generator] ROBOT_URDF ignored: fixed to project include/robot.\n";
    }
    const std::string urdf_path = robot::DefaultProjectUrdfPath();
    if (!std::filesystem::exists(urdf_path)) {
        std::cerr << "Project URDF not found: " << urdf_path << "\n";
        return 2;
    }
    const std::string output_path = (argc >= 3) ? argv[2]
        : robot::DefaultIndustrialPrepPoseLibraryPath();
    const std::string ee_name = (argc >= 4) ? argv[3] : std::string("tool0");

    pinocchio::Model model;
    try {
        pinocchio::urdf::buildModel(urdf_path, model);
    } catch (const std::exception& ex) {
        std::cerr << "Failed to build URDF model: " << ex.what() << "\n";
        return 2;
    }
    pinocchio::Data data(model);

    const pinocchio::FrameIndex fid = model.getFrameId(ee_name);
    if (fid == static_cast<pinocchio::FrameIndex>(-1)) {
        std::cerr << "End-effector frame not found: " << ee_name << "\n";
        return 3;
    }

    const robot::RobotControlSystemConfig cfg = robot::MakeDefaultRobotControlSystemConfig(urdf_path);
    const Eigen::VectorXd qmin = cfg.joint_limits.q_min;
    const Eigen::VectorXd qmax = cfg.joint_limits.q_max;
    const double rot_eq_len = cfg.line_cfg.ik.rotation_equiv_len;

    std::mt19937 rng(0x5A17C0DEu);
    std::uniform_real_distribution<double> uni01(0.0, 1.0);

    std::vector<Candidate> accepted;
    accepted.reserve(2000);

    Eigen::Vector3d pmin = Eigen::Vector3d::Constant(std::numeric_limits<double>::infinity());
    Eigen::Vector3d pmax = Eigen::Vector3d::Constant(-std::numeric_limits<double>::infinity());

    constexpr int kSamples = 20000;
    for (int k = 0; k < kSamples; ++k) {
        Eigen::VectorXd q(model.nq);
        for (int i = 0; i < q.size(); ++i) {
            q[i] = qmin[i] + (qmax[i] - qmin[i]) * uni01(rng);
        }

        pinocchio::forwardKinematics(model, data, q);
        pinocchio::updateFramePlacements(model, data);
        const pinocchio::SE3 T = data.oMf[fid];

        Eigen::MatrixXd J(6, model.nv);
        pinocchio::computeFrameJacobian(model, data, q, fid, pinocchio::LOCAL, J);

        double sigma_full = 0.0;
        double sigma_pos = 0.0;
        ComputeSigma(J, rot_eq_len, &sigma_full, &sigma_pos);
        const double q_margin = MinMarginToLimits(q, qmin, qmax);

        if (q_margin < 0.20) {
            continue;
        }

        Candidate cand;
        cand.q = q;
        cand.p = T.translation();
        cand.sigma_full = sigma_full;
        cand.sigma_pos = sigma_pos;
        cand.q_margin = q_margin;
        cand.score = 2.0 * sigma_full + 1.0 * sigma_pos + 0.2 * q_margin;
        accepted.push_back(cand);
        pmin = pmin.cwiseMin(cand.p);
        pmax = pmax.cwiseMax(cand.p);
    }

    if (accepted.empty()) {
        std::cerr << "No acceptable prep poses found from URDF sampling.\n";
        return 4;
    }

    for (Candidate& cand : accepted) {
        cand.bin_x = BinIndex(cand.p.x(), pmin.x(), pmax.x(), 3);
        cand.bin_y = BinIndex(cand.p.y(), pmin.y(), pmax.y(), 3);
        cand.bin_z = BinIndex(cand.p.z(), pmin.z(), pmax.z(), 2);
    }

    std::sort(accepted.begin(), accepted.end(), [](const Candidate& a, const Candidate& b) {
        return a.score > b.score;
    });

    std::vector<Candidate> selected;
    selected.reserve(24);
    for (const Candidate& cand : accepted) {
        bool same_bin = false;
        for (const Candidate& keep : selected) {
            if (keep.bin_x == cand.bin_x && keep.bin_y == cand.bin_y && keep.bin_z == cand.bin_z) {
                same_bin = true;
                break;
            }
        }
        if (!same_bin) {
            selected.push_back(cand);
        }
        if (selected.size() >= 18) {
            break;
        }
    }
    for (const Candidate& cand : accepted) {
        if (selected.size() >= 24) {
            break;
        }
        bool duplicate = false;
        for (const Candidate& keep : selected) {
            if ((keep.q - cand.q).norm() < 1e-6) {
                duplicate = true;
                break;
            }
        }
        if (!duplicate) {
            selected.push_back(cand);
        }
    }

    std::ofstream ofs(output_path);
    if (!ofs.is_open()) {
        std::cerr << "Failed to open output file: " << output_path << "\n";
        return 5;
    }
    ofs << "# q1,q2,q3,q4,q5,q6,sigma_full,sigma_pos,q_margin,x,y,z\n";
    for (const Candidate& cand : selected) {
        ofs << cand.q[0];
        for (int i = 1; i < cand.q.size(); ++i) {
            ofs << "," << cand.q[i];
        }
        ofs << "," << cand.sigma_full
            << "," << cand.sigma_pos
            << "," << cand.q_margin
            << "," << cand.p.x()
            << "," << cand.p.y()
            << "," << cand.p.z()
            << "\n";
    }

    std::cout << "Generated " << selected.size()
              << " prep poses from " << accepted.size()
              << " accepted URDF samples -> " << output_path << "\n";
    return 0;
}
