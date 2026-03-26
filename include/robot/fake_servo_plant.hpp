#pragma once
#include <Eigen/Dense>
#include <algorithm>
#include <cmath>

// 一个“足够用”的 CSP 虚拟伺服：速度限幅 + 一阶跟随
// 输入: q_cmd(rad)  输出: q_meas(rad)
// 可选：加二阶(加速度)模型，但先用一阶最稳
class FakeServoPlant
{
public:
    void reset(const Eigen::VectorXd& q0)
    {
        q_ = q0;
        if (dq_.size() != q0.size()) dq_.setZero(q0.size());
    }

    void setVmax(const Eigen::VectorXd& vmax_rad_s)
    {
        vmax_ = vmax_rad_s;
    }

    const Eigen::VectorXd& q() const { return q_; }
    const Eigen::VectorXd& dq() const { return dq_; }

    // 一阶：q += clamp(q_cmd - q, ±vmax*dt)
    void stepFirstOrder(const Eigen::VectorXd& q_cmd, double dt)
    {
        if (q_.size() == 0) reset(q_cmd);
        if (vmax_.size() != q_.size()) {
            // 没设 vmax 就给个保守值避免炸
            vmax_.setConstant(q_.size(), 1.0);
        }

        Eigen::VectorXd delta = q_cmd - q_;
        for (int i = 0; i < q_.size(); ++i)
        {
            const double max_step = std::max(1e-9, vmax_[i] * dt);
            const double step = std::clamp(delta[i], -max_step, max_step);
            q_[i] += step;
            dq_[i] = step / std::max(1e-9, dt);
        }
    }

private:
    Eigen::VectorXd q_;
    Eigen::VectorXd dq_;
    Eigen::VectorXd vmax_;
};
