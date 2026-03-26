#pragma once

#include <string>

#include "robot/joint_space_mapper.hpp"
#include "robot/motion_types.hpp"

namespace robot {

class TrajectoryTimeParameterizer {
public:
    explicit TrajectoryTimeParameterizer(const JointSpaceMapper& mapper);

    bool Parameterize(const TimeParameterizationRequest& request,
                      TimeParameterizationResult* out,
                      std::string* error = nullptr) const;

    TimeParameterizationResult Parameterize(const TimeParameterizationRequest& request) const;

    bool EvaluateAt(const TimedJointTrajectory& trajectory,
                    double time_s,
                    TimedJointTrajectoryPoint* out,
                    std::string* error = nullptr) const;

private:
    static bool ValidateRequest(const JointSpaceMapper& mapper,
                                const TimeParameterizationRequest& request,
                                std::string* error);

    static double RequiredDurationForDelta(double abs_delta,
                                           double v_max,
                                           double a_max,
                                           double j_max,
                                           const TimeParameterizerConfig& cfg,
                                           double* v_ratio,
                                           double* a_ratio,
                                           double* j_ratio);

    static bool EvaluateQuinticSegment(const Eigen::VectorXd& q0,
                                       const Eigen::VectorXd& q1,
                                       double duration_s,
                                       double local_time_s,
                                       Eigen::VectorXd* q,
                                       Eigen::VectorXd* dq,
                                       Eigen::VectorXd* ddq,
                                       std::string* error);

    static bool EvaluateSepticSegment(const Eigen::VectorXd& q0,
                                      const Eigen::VectorXd& q1,
                                      const Eigen::VectorXd& dq0,
                                      const Eigen::VectorXd& dq1,
                                      const Eigen::VectorXd& ddq0,
                                      const Eigen::VectorXd& ddq1,
                                      double duration_s,
                                      double local_time_s,
                                      Eigen::VectorXd* q,
                                      Eigen::VectorXd* dq,
                                      Eigen::VectorXd* ddq,
                                      std::string* error);

    bool ParameterizeQuintic(const TimeParameterizationRequest& request,
                             const JointLimits& limits,
                             TimeParameterizationResult* out,
                             std::string* error) const;

    bool ParameterizeSeptic(const TimeParameterizationRequest& request,
                            const JointLimits& limits,
                            TimeParameterizationResult* out,
                            std::string* error) const;

    bool ParameterizeRuckig(const TimeParameterizationRequest& request,
                            const JointLimits& limits,
                            TimeParameterizationResult* out,
                            std::string* error) const;

    const JointSpaceMapper& mapper_;
};

}  // namespace robot
