#pragma once

#include <atomic>
#include <array>
#include <mutex>
#include <string>
#include <vector>

#include <Eigen/Dense>
#include <pinocchio/spatial/se3.hpp>

#include "robot/application_defaults.hpp"
#include "robot/robot_control_system.hpp"

namespace robot {

enum class RobotArmType {
    intersect_6R
};

class RobotAppMotionFacade {
public:
    struct PlanReport {
        bool ok{false};
        std::string reason;
        std::string time_backend;
        double max_v_ratio{0.0};
        double max_a_ratio{0.0};
        double max_j_ratio{0.0};
        double min_sigma{std::numeric_limits<double>::infinity()};
        double min_q_margin{std::numeric_limits<double>::infinity()};
        double max_line_dev_m{0.0};
        double max_rot_err_rad{0.0};
        int N{0};
        double dt{0.0};
        double T_total{0.0};
    };

    struct Segment {
        std::vector<std::array<double, 6>> samples_hw;
        Eigen::MatrixXd q_model;
        double dt{0.0};
        bool valid{false};
        double max_v_ratio{0.0};
        double max_a_ratio{0.0};
        double max_j_ratio{0.0};
        double min_sigma{std::numeric_limits<double>::infinity()};
        double min_q_margin{std::numeric_limits<double>::infinity()};
        double max_line_dev_m{0.0};
        double max_rot_err_rad{0.0};
    };

    RobotAppMotionFacade(RobotArmType type,
                         RotationRepresentationType rot_type,
                         double control_cycle_s,
                         const Eigen::VectorXd& k_weight,
                         const Eigen::VectorXd& k_a,
                         const Eigen::VectorXd& k_d,
                         const Eigen::VectorXd& qmax_in,
                         const Eigen::VectorXd& qmin_in,
                         const Eigen::VectorXd& vmax_in,
                         const Eigen::Matrix4d& base_to_station,
                         const Eigen::Matrix4d& tool_to_wrist);

    bool Load_URDF(const std::string& urdf_path,
                   const std::string& tool_frame = "tool0",
                   const std::string& tcp_frame = "");

    void SyncToFeedbackIdle(const Eigen::VectorXd& q_meas, bool clear_queue);
    inline void SyncToFeedbackIdle(const Eigen::VectorXd& q_meas) { SyncToFeedbackIdle(q_meas, true); }
    void Reset_Position_Control(const Eigen::VectorXd& q_meas);
    void Reset_Position_Control();
    void Update_Feedback(const Eigen::VectorXd& q_meas, double dt_meas);
    Eigen::VectorXd HwToModel(const Eigen::VectorXd& q_hw) const;
    Eigen::VectorXd ModelToHw(const Eigen::VectorXd& q_model) const;
    void Request_Stop_RT();

    bool Is_Motion_Active() const;
    bool Is_Motion_Active_Atomic() const;
    bool Has_Pending_Motion() const;
    void Stop_Motion();
    void Check_FK_Pose_SE3_Roundtrip(const Eigen::VectorXd& q_hw);
    Eigen::VectorXd Where_Is_Tool(const Eigen::VectorXd& theta_);

    void Set_tool_to_wrist_pose(const Eigen::VectorXd& pose_tool_to_wrist);
    void Set_wrist_to_tool_pose(const Eigen::VectorXd& pose_wrist_to_tool);
    void Set_Joint_Angle_Offset(const Eigen::VectorXd& offset_rad);
    void Set_Joint_Angle_Sign(const Eigen::VectorXd& sign);
    void Set_Joint_Speed_Limit(const Eigen::VectorXd& vmax_rad_s);
    void Set_Joint_Accel_Limit(const Eigen::VectorXd& amax_rad_s2);
    void Set_Joint_Jerk_Limit(const Eigen::VectorXd& jmax_rad_s3);
    void Set_Time_Parameterization_Backend(TimeParameterizationBackend backend);
    void Set_Ruckig_Knot_Velocity_Experiment(bool enable);
    TimeParameterizationBackend Get_Time_Parameterization_Backend() const;
    std::string Get_Time_Parameterization_Backend_Name() const;
    void Enable_Post_VAJ_Limiter(bool enable);
    void Set_Cartesian_TCP_Speed_Limits(double v_lin_m_s, double w_ang_rad_s);
    void Set_Cartesian_TCP_Limits(double v_lin_m_s, double a_lin_m_s2, double j_lin_m_s3);
    bool ComputeJointVelocityFromBaseTwist(const Eigen::VectorXd& q_hw,
                                           const Eigen::VectorXd& twist_base_posrot,
                                           Eigen::VectorXd* dq_hw_out,
                                           double* sigma_pos_out = nullptr,
                                           std::string* error = nullptr) const;
    void Set_Singularity_SigmaMin_Threshold(double thr);
    void Set_DLS_Lambda_Range(double lambda_min, double lambda_max);
    void Set_DLS_Lambda_Cap(double lambda_cap);
    void Set_Cartesian_IK_Gain(double gain);
    void Set_Cartesian_IK_Solver_Params(int max_iters, double eps_pos_m, double eps_rot_rad);
    void Set_Cartesian_Tolerances(double tol_pos_m, double tol_rot_rad);
    double Get_IK_Eps_Pos() const;
    double Get_IK_Eps_Rot() const;
    void Set_IK_Refine_Params(int iters, double eps_pos_m, double eps_rot_rad);
    void Enable_Cartesian_TCP_Speed_Limit(bool enable);
    void Set_CartPlan_Log(bool enable, int level);

    bool Enqueue_Joint_PTP(const Eigen::VectorXd& q_target);
    bool Enqueue_Joint_Sequence(const Eigen::MatrixXd& joint_sequence);
    bool Enqueue_Preplanned_TimeResult(const TimeParameterizationResult& time_result,
                                       const std::string& label);
    bool Enqueue_Cartesian_Line(const Eigen::VectorXd& tool_pose_target);
    bool Enqueue_Cartesian_Line_IndustrialFast(const Eigen::VectorXd& tool_pose_target);
    bool Enqueue_Cartesian_Line_ToolRelative(const Eigen::VectorXd& delta_pose_tool);
    bool Enqueue_Cartesian_Arc(const Eigen::VectorXd& via_pose_target,
                               const Eigen::VectorXd& tool_pose_target);

    bool Step_Position_Control(Eigen::VectorXd& q_cmd);
    bool Step_Position_Control(Eigen::VectorXd& q_cmd, double dt_meas);
    double Get_Control_Cycle() const { return dt_; }

    long long Consume_Feedback_Pending_Us();
    long long Consume_Last_Lock_Wait_Us();
    void Report_Runtime_Planner_Guard_Clamp(int clamp_axes, double worst_lead);
    void Consume_Runtime_Planner_Guard_Stats(int* clamp_events, double* worst_lead);
    bool TryGet_Last_Planned_Hw(Eigen::VectorXd& q_plan_hw) const;
    bool TryGet_Last_Planned_Dq_Hw(Eigen::VectorXd& dq_plan_hw) const;
    bool TryGet_Last_Send_Hw(Eigen::VectorXd& q_send_hw) const;
    bool TryGet_Last_Dq_Out_Hw(Eigen::VectorXd& dq_out_hw) const;

    bool SelfTest_MoveJ(const Eigen::VectorXd& q_start_hw,
                        const Eigen::VectorXd& q_goal_hw,
                        Eigen::MatrixXd* q_traj_out,
                        PlanReport* rep,
                        TimeParameterizationResult* time_result_out = nullptr) const;
    bool SelfTest_MoveJSequence(const Eigen::MatrixXd& joint_sequence_hw,
                                Eigen::MatrixXd* q_traj_out,
                                PlanReport* rep,
                                TimeParameterizationResult* time_result_out = nullptr,
                                const std::vector<double>* preferred_segment_durations_s = nullptr) const;
    bool SelfTest_MoveL(const Eigen::VectorXd& q_start_hw,
                        const Eigen::VectorXd& tool_pose_target,
                        Eigen::MatrixXd* q_traj_out,
                        PlanReport* rep,
                        TimeParameterizationResult* time_result_out = nullptr) const;
    bool SelfTest_MoveL(const Eigen::VectorXd& q_start_hw,
                        const Eigen::VectorXd& q_ref_hw,
                        const Eigen::VectorXd& tool_pose_target,
                        Eigen::MatrixXd* q_traj_out,
                        PlanReport* rep,
                        TimeParameterizationResult* time_result_out = nullptr) const;
    bool SelfTest_MoveL_SE3(const Eigen::VectorXd& q_start_hw,
                            const pinocchio::SE3& target_tcp,
                            Eigen::MatrixXd* q_traj_out,
                            PlanReport* rep,
                            TimeParameterizationResult* time_result_out = nullptr) const;
    bool SelfTest_MoveL_IndustrialFast(const Eigen::VectorXd& q_start_hw,
                                       const Eigen::VectorXd& tool_pose_target,
                                       Eigen::MatrixXd* q_traj_out,
                                       PlanReport* rep,
                                       TimeParameterizationResult* time_result_out = nullptr) const;
    bool SelfTest_MoveL_IndustrialFast_SE3(const Eigen::VectorXd& q_start_hw,
                                           const pinocchio::SE3& target_tcp,
                                           Eigen::MatrixXd* q_traj_out,
                                           PlanReport* rep,
                                           TimeParameterizationResult* time_result_out = nullptr) const;
    bool SelfTest_MoveC(const Eigen::VectorXd& q_start_hw,
                        const Eigen::VectorXd& via_pose_target,
                        const Eigen::VectorXd& tool_pose_target,
                        Eigen::MatrixXd* q_traj_out,
                        PlanReport* rep,
                        TimeParameterizationResult* time_result_out = nullptr,
                        bool override_ik_mode = false,
                        IkTaskMode ik_mode_override = IkTaskMode::Full6D) const;
    bool SelfTest_JacobianTcpConsistency(const Eigen::VectorXd& q_hw,
                                         int samples,
                                         double dq_eps,
                                         double* max_err_out,
                                         PlanReport* rep) const;

    pinocchio::SE3 Debug_GetTcpSE3_FromHw(const Eigen::VectorXd& q_hw) const;
    bool Debug_SolveIK_TcpSE3(const Eigen::VectorXd& q_seed_hw,
                              const pinocchio::SE3& T_tcp_target,
                              Eigen::VectorXd* q_sol_hw,
                              PlanReport* rep) const;

    pinocchio::SE3 fkTool(const Eigen::VectorXd& q_model) const;
    bool ikDLS(const pinocchio::SE3& T_target,
               Eigen::VectorXd& q_io,
               const Eigen::VectorXd& q_ref,
               double* out_best_pos = nullptr,
               double* out_best_rot = nullptr) const;
    bool planMoveL(const Eigen::VectorXd& q_start_model,
                   const pinocchio::SE3& T_target,
                   Segment& out) const;
    bool SampleTrajectory(const TimedJointTrajectory& trajectory,
                          double sample_dt_s,
                          std::vector<TimedJointTrajectoryPoint>* samples_out,
                          std::string* error = nullptr) const;
    bool Debug_EvaluateTrajectoryAt(const TimedJointTrajectory& trajectory,
                                    double time_s,
                                    TimedJointTrajectoryPoint* point_out,
                                    std::string* error = nullptr) const;

private:
    static bool PoseFromVec(RotationRepresentationType rep,
                            const Eigen::VectorXd& pose6,
                            pinocchio::SE3* out,
                            std::string* error);
    static Eigen::VectorXd PoseToVec(RotationRepresentationType rep,
                                     const pinocchio::SE3& T);
    static Eigen::MatrixXd KnotsToMatrix(const std::vector<QModel>& knots);
    static void FillPlanReportFromTimeAndCartesian(const TimeParameterizationResult& time_result,
                                                   const CartesianLinePlanResult& line_result,
                                                   PlanReport* rep);

    bool EnsureInitialized(std::string* error) const;
    void ApplyLiveConfigLocked();
    bool TryGetCurrentStartHwLocked(QHw* q_hw, std::string* error) const;
    bool BuildJointPathFromHwSequenceLocked(const std::vector<Eigen::VectorXd>& hw_knots,
                                            JointPath* out,
                                            std::string* error) const;
    bool EnqueueTimedResultLocked(const TimeParameterizationResult& time_result,
                                  const std::string& label,
                                  PlanReport* rep,
                                  std::string* error);
    bool PlanJointPathLocked(const JointPath& joint_path,
                             const std::string& label,
                             PlanReport* rep,
                             TimeParameterizationResult* out,
                             const TimeParameterizerConfig* cfg_override,
                             const std::vector<double>* preferred_segment_durations_s,
                             std::string* error) const;
    bool ShouldDropMicroTrajectoryLocked(const TimeParameterizationResult& time_result,
                                         const std::string& label,
                                         std::string* detail) const;
    bool TryRetimedStabilizedTrajectoryLocked(const TimeParameterizationResult& in_time_result,
                                              const std::string& label,
                                              TimeParameterizationResult* out_time_result,
                                              std::string* detail) const;
    void ResetPostVAJLimiterLocked(const Eigen::VectorXd& q_hw);
    bool ApplyPostVAJLimiterLocked(const MotionExecutorOutput& out,
                                   double dt_s,
                                   Eigen::VectorXd* q_cmd,
                                   std::string* error);
    void UpdateLastOutputsLocked(const MotionExecutorOutput& out);

    mutable std::mutex mtx_;
    RobotControlSystem system_;
    RobotControlSystemConfig cfg_;
    RobotArmType type_{RobotArmType::intersect_6R};
    double dt_{0.008};

    bool initialized_{false};
    std::atomic<bool> stop_requested_{false};
    bool post_vaj_limiter_{false};
    bool post_vaj_state_valid_{false};
    bool cart_speed_limit_enabled_{false};
    bool cart_plan_log_{false};
    int cart_plan_log_level_{0};

    double tcp_v_lin_limit_{0.12};
    double tcp_w_ang_limit_{0.60};
    double tcp_a_lin_limit_{0.50};
    double tcp_j_lin_limit_{2.00};

    int ik_refine_iters_{0};
    double ik_refine_eps_pos_{1e-3};
    double ik_refine_eps_rot_{1e-2};

    Eigen::VectorXd last_feedback_hw_;
    bool has_feedback_{false};
    double last_feedback_dt_{0.0};

    Eigen::VectorXd last_planned_hw_;
    Eigen::VectorXd last_dq_plan_hw_;
    Eigen::VectorXd last_send_hw_;
    Eigen::VectorXd last_dq_out_hw_;
    Eigen::VectorXd post_vaj_q_hw_;
    Eigen::VectorXd post_vaj_dq_hw_;
    Eigen::VectorXd post_vaj_ddq_hw_;

    double post_vaj_vel_scale_{0.55};
    double post_vaj_accel_scale_{0.35};
    double post_vaj_jerk_scale_{0.20};
    double post_vaj_snap_tol_rad_{2e-4};
    double post_vaj_pos_blend_span_rad_{1.5e-3};
    bool post_vaj_run_shaping_{false};
    double post_vaj_run_path_weight_{0.82};
    double post_vaj_run_blend_span_scale_{4.0};
    double post_vaj_run_dq_damping_{0.96};
    double post_vaj_run_ddq_damping_{0.92};

    bool global_motion_stabilizer_enable_{true};
    bool global_micro_motion_drop_enable_{true};
    int global_stabilizer_max_knots_{220};
    double global_micro_motion_max_delta_rad_{2e-4};
    double global_micro_motion_max_time_s_{0.12};
    double global_stabilizer_only_shorter_than_s_{3.0};
    double global_stabilizer_v_ratio_trigger_{0.96};
    double global_stabilizer_a_ratio_trigger_{0.24};
    double global_stabilizer_j_ratio_trigger_{0.24};
    double global_stabilizer_v_ratio_target_{0.88};
    double global_stabilizer_a_ratio_target_{0.16};
    double global_stabilizer_j_ratio_target_{0.14};
    double global_stabilizer_max_stretch_{2.4};
    double global_stabilizer_max_total_scale_{2.8};
    bool global_stabilizer_log_{true};

    std::atomic<long long> fb_pending_us_{0};
    std::atomic<long long> last_lock_wait_us_{0};
    std::atomic<bool> motion_active_atomic_{false};
    std::atomic<int> rt_planner_guard_clamp_events_{0};
    std::atomic<double> rt_planner_guard_worst_lead_{0.0};
};

}  // namespace robot
