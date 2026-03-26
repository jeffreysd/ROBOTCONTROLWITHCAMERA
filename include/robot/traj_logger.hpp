#pragma once
#include <Eigen/Dense>
#include <fstream>
#include <iomanip>
#include <string>
#include <vector>
#include <algorithm>
#include <cmath>

struct TrajStats
{
    Eigen::VectorXd max_abs_dq;
    Eigen::VectorXd max_abs_ddq;
    Eigen::VectorXd max_abs_jerk;
    Eigen::VectorXd max_abs_err;
    int vmax_violate_cnt = 0;
    int nan_cnt = 0;

    void init(int n)
    {
        max_abs_dq.setZero(n);
        max_abs_ddq.setZero(n);
        max_abs_jerk.setZero(n);
        max_abs_err.setZero(n);
    }
};

class TrajLogger
{
public:
    bool open(const std::string& path, int dof)
    {
        dof_ = dof;
        ofs_.open(path);
        if (!ofs_.is_open()) return false;

        ofs_ << "t";
        for (int i = 0; i < dof_; ++i) ofs_ << ",q_cmd_" << i;
        for (int i = 0; i < dof_; ++i) ofs_ << ",q_meas_" << i;
        for (int i = 0; i < dof_; ++i) ofs_ << ",dq_cmd_" << i;
        for (int i = 0; i < dof_; ++i) ofs_ << ",dq_meas_" << i;
        for (int i = 0; i < dof_; ++i) ofs_ << ",err_" << i;
        ofs_ << "\n";

        stats_.init(dof_);
        first_ = true;
        return true;
    }

    void setVmax(const Eigen::VectorXd& vmax_rad_s) { vmax_ = vmax_rad_s; }

    void push(double t,
              const Eigen::VectorXd& q_cmd,
              const Eigen::VectorXd& q_meas,
              const Eigen::VectorXd& dq_meas,
              double dt)
    {
        if (!ofs_.is_open()) return;
        if (q_cmd.size() != dof_ || q_meas.size() != dof_) return;

        // dq_cmd 差分
        Eigen::VectorXd dq_cmd = Eigen::VectorXd::Zero(dof_);
        Eigen::VectorXd ddq_cmd = Eigen::VectorXd::Zero(dof_);
        Eigen::VectorXd jerk_cmd = Eigen::VectorXd::Zero(dof_);

        if (!first_)
        {
            dq_cmd = (q_cmd - q_cmd_prev_) / std::max(1e-9, dt);
            Eigen::VectorXd dq_prev = (q_cmd_prev_ - q_cmd_prev2_) / std::max(1e-9, dt);
            ddq_cmd = (dq_cmd - dq_prev) / std::max(1e-9, dt);

            Eigen::VectorXd ddq_prev = (dq_prev - dq_cmd_prev2_) / std::max(1e-9, dt);
            jerk_cmd = (ddq_cmd - ddq_prev) / std::max(1e-9, dt);
        }

        // 误差
        Eigen::VectorXd err = q_cmd - q_meas;

        // NaN 检查
        if (!q_cmd.allFinite() || !q_meas.allFinite()) stats_.nan_cnt++;

        // vmax 检查
        if (vmax_.size() == dof_ && !first_)
        {
            for (int i = 0; i < dof_; ++i)
            {
                if (std::abs(dq_cmd[i]) > vmax_[i] + 1e-6) stats_.vmax_violate_cnt++;
            }
        }

        // 统计最大值
        for (int i = 0; i < dof_; ++i)
        {
            stats_.max_abs_dq[i]   = std::max(stats_.max_abs_dq[i],   std::abs(dq_cmd[i]));
            stats_.max_abs_ddq[i]  = std::max(stats_.max_abs_ddq[i],  std::abs(ddq_cmd[i]));
            stats_.max_abs_jerk[i] = std::max(stats_.max_abs_jerk[i], std::abs(jerk_cmd[i]));
            stats_.max_abs_err[i]  = std::max(stats_.max_abs_err[i],  std::abs(err[i]));
        }

        // 写 CSV
        ofs_ << std::fixed << std::setprecision(9) << t;
        for (int i = 0; i < dof_; ++i) ofs_ << "," << q_cmd[i];
        for (int i = 0; i < dof_; ++i) ofs_ << "," << q_meas[i];
        for (int i = 0; i < dof_; ++i) ofs_ << "," << dq_cmd[i];
        for (int i = 0; i < dof_; ++i) ofs_ << "," << dq_meas[i];
        for (int i = 0; i < dof_; ++i) ofs_ << "," << err[i];
        ofs_ << "\n";

        // 更新历史
        if (first_)
        {
            q_cmd_prev2_ = q_cmd;
            q_cmd_prev_ = q_cmd;
            dq_cmd_prev2_.setZero(dof_);
            first_ = false;
        }
        else
        {
            q_cmd_prev2_ = q_cmd_prev_;
            q_cmd_prev_ = q_cmd;
            dq_cmd_prev2_ = ddq_cmd; // 存上一拍 ddq 作为 jerk 的 prev（粗略足够用于尖峰检测）
        }
    }

    void close() { if (ofs_.is_open()) ofs_.close(); }

    const TrajStats& stats() const { return stats_; }

private:
    int dof_{0};
    bool first_{true};
    std::ofstream ofs_;

    Eigen::VectorXd vmax_;
    Eigen::VectorXd q_cmd_prev_;
    Eigen::VectorXd q_cmd_prev2_;
    Eigen::VectorXd dq_cmd_prev2_; // 这里借用存 ddq_prev，用于 jerk 粗估

    TrajStats stats_;
};
