// Offline planner self-test (case90002-style), independent of main.
// Build: add this file if you want a standalone executable; otherwise it is harmless to compile into your project.
#include <Eigen/Dense>
#include <iostream>
#include <string>

#include <pinocchio/parsers/urdf.hpp>
#include <pinocchio/algorithm/frames.hpp>
#include <pinocchio/algorithm/kinematics.hpp>

#include "planner_golden_movel.hpp"

static void PrintReport(const std::string& tag, const golden_planner::PlanReport& r, const golden_planner::Trajectory& tr)
{
    std::cout << "[selftest][" << tag << "] ok=" << (r.ok ? 1 : 0)
              << " reason=" << (r.reason.empty() ? "(none)" : r.reason)
              << " max_v_ratio=" << r.max_v_ratio
              << " max_a_ratio=" << r.max_a_ratio
              << " max_j_ratio=" << r.max_j_ratio
              << " min_sigma=" << r.min_sigma
              << " min_q_margin(rad)=" << r.min_q_margin
              << " max_line_dev(m)=" << r.max_line_dev_m
              << " max_rot_err(rad)=" << r.max_rot_err_rad
              << " N=" << (int)tr.q.cols()
              << " dt=" << r.dt_used
              << " T=" << r.T_used
              << "\n";
}

int main(int argc, char** argv)
{
    if (argc < 3)
    {
        std::cerr << "Usage: " << argv[0] << " <urdf_path> <ee_frame_name>\n";
        return 2;
    }
    const std::string urdf_path = argv[1];
    const std::string ee_name = argv[2];

    pinocchio::Model model;
    pinocchio::urdf::buildModel(urdf_path, model);
    pinocchio::Data data(model);

    pinocchio::FrameIndex fid = model.getFrameId(ee_name);
    if (fid == (pinocchio::FrameIndex)-1)
    {
        std::cerr << "Frame not found: " << ee_name << "\n";
        return 3;
    }

    golden_planner::Settings S;
    S.dt = 0.004;

    // Put your actual limits here (rad, rad/s, rad/s^2, rad/s^3)
    S.qmin = Eigen::VectorXd::Constant(6, -10);
    S.qmax = Eigen::VectorXd::Constant(6,  10);
    S.vmax = Eigen::VectorXd::Constant(6,  1.0);
    S.amax = Eigen::VectorXd::Constant(6,  5.0);
    S.jmax = Eigen::VectorXd::Constant(6,  50.0);

    S.sigma_fail = 1e-6;
    S.sigma_slow = 5e-4;

    golden_planner::GoldenPlanner planner(model, fid, S);

    Eigen::VectorXd q0(6), q1(6);
    q0.setZero();
    q1 = q0;
    q1[0] = 0.2; q1[2] = 0.2;

    golden_planner::Trajectory trJ, trL;
    golden_planner::PlanReport rJ, rL;

    bool okJ = planner.PlanMoveJ(q0, q1, trJ, &rJ);
    PrintReport("MoveJ", rJ, trJ);

    // MoveL: from current tool pose move +5cm in x (world)
    pinocchio::forwardKinematics(model, data, q0);
    pinocchio::updateFramePlacements(model, data);
    pinocchio::SE3 T0 = data.oMf[fid];

    pinocchio::SE3 T1 = T0;
    T1.translation()[0] += 0.05;

    bool okL = planner.PlanMoveL(q0, T1, trL, &rL);
    PrintReport("MoveL", rL, trL);

    return (okJ && okL) ? 0 : 1;
}