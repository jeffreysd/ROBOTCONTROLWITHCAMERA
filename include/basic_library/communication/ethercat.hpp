#ifndef ETHERCAT_HPP
#define ETHERCAT_HPP

#include <atomic>
#include <cstdint>
#include <thread>
#include <tuple>
#include <vector>
#include <array>
#include <mutex>

#include "eigen3/Eigen/Dense"
#include "ecrt.h"

#include "motor.hpp"
#include "ethercat_config.hpp"

/**
 * CSP（Cyclic Synchronous Position）模式：0x6060 = 0x08
 * - OP Enabled 后：每个周期下发 607A 目标位置（一般不需要 0x6040 的 New set-point 位触发）
 * - 0x6040：主要用于 DS402 状态机（0x06/0x07/0x0F）以及 fault reset（0x80）
 *
 * 为了便于和 PP 版本对比，本版本保留你上层可能用到的新增接口：
 * - Enable_RT_Streaming / Set_Target_Joint_Position
 * - Request_Shutdown / Disable_Motor_Safe
 * - Has_Fault
 *
 * 另外保留 Set_PP_Control_Options() 作为“兼容接口”（在 CSP 下不会改变控制行为，仅为上层复用代码而保留）。
 */
class EtherCATMaster
{
public:


// ---- build/patch identification ----

// Deadband for target encoder counts (prevents +/-1 count dithering causing vibration)
    enum { AXES = SLAVE_NUMBER * MOTOR_PER_SLAVE };

    explicit EtherCATMaster(std::vector<std::tuple<MotorOperationMode, int8_t, double, uint64_t, int64_t> > motor_params);
    ~EtherCATMaster();

    Motor motor[AXES];

    void Set_RT_CPU_Affinity(int cpu_id);
    // ===== 状态 =====
    bool Get_move_complete_flag() const { return move_complete_flag_.load(std::memory_order_relaxed); }
    bool Get_init_complete_flag() const { return init_complete_flag_.load(std::memory_order_relaxed); }
    bool Get_move_complete_flag(void);
    bool Get_init_complete_flag(void);

    bool Is_Process_Data_Ready() const { return pdo_ready_latched_.load(std::memory_order_relaxed); }

    
    // ===== 诊断快照（RT shadow，非阻塞读取） =====
    struct AxisDiag
    {
        uint16_t status_word{0};
        int8_t   mode_display{0};
        uint16_t error_code{0};
        int32_t  following_error{0};
        int32_t  actual_position_enc{0};
    };
    bool Get_Axis_Diag(std::array<AxisDiag, AXES>& out) const;

    enum class CommFaultCause : int
    {
        none = 0,
        hardware = 1,
        program = 2,
        mixed = 3,
        unknown = 4
    };
    enum : uint32_t
    {
        kCommDiagFlagWcDrop = 1u << 0,
        kCommDiagFlagPdoNotReady = 1u << 1,
        kCommDiagFlagDs402Fault = 1u << 2,
        kCommDiagFlagDriveErrorCode = 1u << 3,
        kCommDiagFlagFollowingErrorLarge = 1u << 4,
        kCommDiagFlagRtLagSpike = 1u << 5,
        kCommDiagFlagOpNotEnabledLong = 1u << 6
    };
    struct CommFaultDiagnosis
    {
        bool comm_fault_active{false};
        bool drive_fault_active{false};
        int fault_axis{-1};
        uint16_t status_word{0};
        uint16_t error_code{0};
        int32_t following_error{0};
        uint32_t wc_bad_consec{0};
        uint32_t op_not_enabled_consec{0};
        int64_t rt_cycle_lag_ns{0};
        int64_t rt_cycle_lag_max_ns{0};
        uint64_t rt_overrun_total{0};
        CommFaultCause cause{CommFaultCause::none};
        uint32_t hw_score{0};
        uint32_t sw_score{0};
        uint32_t cause_flags{0};
        uint64_t update_seq{0};
    };
    bool Get_Comm_Fault_Diagnosis(CommFaultDiagnosis& out) const;
    static const char* CommFaultCauseToString(CommFaultCause cause);

// ===== 旧接口：轨迹矩阵（rad） =====
    void Start_Move(Eigen::MatrixXd target_theta);

    // ===== 读取关节角（rad） =====
    Eigen::VectorXd Get_Joint_Angle();
    // ===== 读取关节角（rad）- RT safe (no heap alloc) =====
    // NOTE:
    //   - out MUST be pre-sized to AXES (typically 6)
    //   - function will NOT resize out, to avoid heap allocations in RT thread
    //   - returns false if not initialized or size mismatch
    bool Get_Joint_Angle_Inplace(Eigen::VectorXd& out);
    bool Calculate_all_motor_origin_encoder_value(std::vector<double> all_shaft_angle_rad);

    void Enable_CSP_Ack_Gating(bool en);
    bool Get_CSP_Ack_Gating() const { return csp_ack_gate_.load(std::memory_order_relaxed); }
    // ===== 你补充：RT streaming（rad） =====
    void Enable_RT_Streaming(bool enable);
    void Set_Target_Joint_Position(const Eigen::VectorXd& q_cmd);
    // Safety hold: keep drives in disabled/safe state while keeping process online.
    // When enabled, RT loop suppresses auto fault-reset and re-enable sequences.
    void Set_Safety_Hold(bool hold);
    bool Get_Safety_Hold() const { return safety_hold_.load(std::memory_order_relaxed); }

    // CSP target deadband (encoder counts)
void Set_Target_Deadband_Counts(int counts);
int  Get_Target_Deadband_Counts() const;

// Build/version stamp for runtime verification
    const char* Get_Patch_Version() const;

   // ===== command shaping (CSP position smoothing) =====
    void Set_Joint_Command_Limits(const Eigen::VectorXd& vmax, const Eigen::VectorXd& amax, const Eigen::VectorXd& jmax);
    void Enable_Command_Shaper(bool enable);

    // ===== 你补充：安全停机（不可删除） =====
    void Request_Shutdown();
    bool Shutdown_Complete() const { return shutdown_complete_.load(std::memory_order_relaxed); }
    void Disable_Motor_Safe();

    // ===== 你补充：故障查询（不可删除） =====
    bool Has_Fault() const;
    int  Last_Fault_Axis() const { return last_fault_axis_.load(std::memory_order_relaxed); }

    // ===== 兼容接口：在 CSP 版本里不生效，仅保留函数签名 =====
    void Set_PP_Control_Options(bool immediate, bool relative, bool halt, bool keep_vel);

    // ===== 在线刚度参数（非 RT SDO 通道） =====
    struct AxisManualStiffnessParams
    {
        uint32_t regulator_basic_control_raw{0}; // 0x21C6
        uint16_t pos_stiff_gain_1{0};            // 0x21C8
        uint16_t pos_stiff_gain_2{0};            // 0x21C9
        uint16_t vel_stiff_gain_1{0};            // 0x21CA
        uint16_t vel_stiff_gain_2{0};            // 0x21CB
        uint32_t vel_int_time_us_1{0};           // 0x2166
        uint32_t vel_int_time_us_2{0};           // 0x2168
    };

    bool Set_Axis_Manual_Stiffness_Mode(int axis, bool save_to_eeprom = false);
    bool Set_Axis_Manual_Stiffness_Online(
        int axis,
        uint16_t pos_stiff_gain,
        uint16_t vel_stiff_gain,
        uint32_t vel_int_time_us,
        int profile_no = 1,
        bool save_to_eeprom = false);
    bool Set_All_Axes_Manual_Stiffness_Online(
        const std::array<uint16_t, AXES>& pos_stiff_gain,
        const std::array<uint16_t, AXES>& vel_stiff_gain,
        const std::array<uint32_t, AXES>& vel_int_time_us,
        int profile_no = 1,
        bool save_to_eeprom = false);
    bool Get_Axis_Manual_Stiffness_Params(int axis, AxisManualStiffnessParams& out);
    bool Get_All_Axes_Manual_Stiffness_Params(std::array<AxisManualStiffnessParams, AXES>& out);

    // 封装函数：按整机一次性在线调整刚度（可选：先切手动刚度模式、回读校验）
    bool Apply_Online_Stiffness_Profile(
        const std::array<uint16_t, AXES>& pos_stiff_gain,
        const std::array<uint16_t, AXES>& vel_stiff_gain,
        const std::array<uint32_t, AXES>& vel_int_time_us,
        int profile_no = 1,
        bool enable_manual_mode = true,
        bool save_to_eeprom = false,
        bool verify_readback = true,
        std::array<AxisManualStiffnessParams, AXES>* readback_out = nullptr);

private:
    // IGH
    ec_master_t* master_{0};
    ec_domain_t* domain_{0};
    ec_slave_config_t* sc_[SLAVE_NUMBER]{0};
    PDOData* pdo_{0};

    ec_master_state_t master_state_{};
    ec_domain_state_t domain_state_{};
    ec_slave_config_state_t sc_state_[SLAVE_NUMBER]{};


    // RT thread
    std::atomic<bool> running_{false};
    std::thread rt_thread_;
    std::atomic<int> rt_cpu_id_{-1};

    // shared trajectory
    mutable std::mutex traj_mutex_;
    Eigen::MatrixXd traj_q_;
    uint64_t traj_step_{0};

    // flags
    std::atomic<bool> init_complete_flag_{false};
    std::atomic<bool> move_complete_flag_{true};

    // PDO ready latch
    static const uint32_t kPdoReadyCycles =
        (uint32_t)((200000000ULL + (uint64_t)CYCLE_TIME - 1ULL) / (uint64_t)CYCLE_TIME);
    static const uint32_t kPdoClearBadCycles =
        (uint32_t)((50000000ULL + (uint64_t)CYCLE_TIME - 1ULL) / (uint64_t)CYCLE_TIME);
    // Allow short OP-Enabled flickers without immediately dropping init_complete,
    // which otherwise causes visible 0.5-1.0s motion discontinuities.
    static const uint32_t kOpDisableBadCycles =
        (uint32_t)((250000000ULL + (uint64_t)CYCLE_TIME - 1ULL) / (uint64_t)CYCLE_TIME);

    std::atomic<uint32_t> op_good_cycles_{0};
    std::atomic<uint32_t> wc_bad_consec_{0};
    std::atomic<bool> pdo_ready_latched_{false};
    std::atomic<uint32_t> op_enabled_stable_cycles_{0};
    std::atomic<uint32_t> op_not_enabled_consec_{0};
    std::atomic<uint64_t> rt_cycle_overrun_total_{0};
    std::atomic<int64_t> rt_cycle_lag_ns_{0};
    std::atomic<int64_t> rt_cycle_lag_max_ns_{0};

    // fault
    std::atomic<bool> fault_active_{false};
    std::atomic<int>  last_fault_axis_{-1};
    // comm fault diagnosis shadow (RT thread updates, non-RT reads)
    std::atomic<uint64_t> comm_diag_seq_{0};
    std::atomic<bool> comm_diag_active_{false};
    std::atomic<bool> comm_diag_drive_fault_{false};
    std::atomic<int> comm_diag_fault_axis_{-1};
    std::atomic<uint16_t> comm_diag_status_word_{0};
    std::atomic<uint16_t> comm_diag_error_code_{0};
    std::atomic<int32_t> comm_diag_following_error_{0};
    std::atomic<int> comm_diag_cause_{(int)CommFaultCause::none};
    std::atomic<uint32_t> comm_diag_hw_score_{0};
    std::atomic<uint32_t> comm_diag_sw_score_{0};
    std::atomic<uint32_t> comm_diag_flags_{0};
    // streaming (seqlock)
    std::atomic<bool>     rt_stream_enabled_{false};
    std::atomic<bool>     stream_has_target_{false};
    std::atomic<bool>     safety_hold_{false};
    std::atomic<uint64_t> stream_seq_{0};                // odd writing, even stable
    std::array<int32_t, AXES> stream_target_enc_{};
    uint64_t last_stream_applied_seq_{0};
 


    // command shaper (position set-point smoothing in CSP)
    std::atomic<bool> shaper_enabled_{false};
    std::atomic<bool> shaper_reset_pending_{false};
    std::array<double, AXES> cmd_vmax_{};
    std::array<double, AXES> cmd_amax_{};
    std::array<double, AXES> cmd_jmax_{};
    std::array<double, AXES> shaper_q_{};
    std::array<double, AXES> shaper_dq_{};
    std::array<double, AXES> shaper_ddq_{};
    std::atomic<bool> csp_ack_gate_{false};
    bool shaper_state_valid_{false};


// target write deadband (counts): default to 0 for planner setpoint fidelity.
// Non-zero deadband can be enabled explicitly via runtime config/env.
std::atomic<int> target_deadband_counts_{0};
std::array<int32_t, AXES> last_sent_target_enc_{};
std::array<uint8_t, AXES> last_sent_target_valid_{};

    // feedback shadow

    // diag shadow (RT thread updates, non-RT reads)
    std::array<std::atomic<uint16_t>, AXES> status_word_shadow_{};
    std::array<std::atomic<int8_t>,  AXES> mode_disp_shadow_{};
    std::array<std::atomic<uint16_t>, AXES> error_code_shadow_{};
    std::array<std::atomic<int32_t>, AXES> following_error_shadow_{};
    std::array<std::atomic<int32_t>, AXES> actual_enc_shadow_{};

    // shutdown
    std::atomic<bool> shutdown_requested_{false};
    std::atomic<bool> shutdown_complete_{false};
    uint32_t shutdown_good_cycles_{0};

private:
    void Start_RT();
    void Stop_RT();
    void Cyclic_Task();

    // RT helpers
    void Update_Pdo_Ready_Latch(const ec_domain_state_t& ds);
    void Update_Shadow_Feedback();
    void Update_Fault_Flag_RT();

    void Enable_Motor_RT_CSP();
    void Apply_Targets_RT_CSP(bool has_target, const int32_t* enc_targets); // enc_targets may be nullptr -> hold
    void Apply_Safety_Hold_RT();

    // non-RT SDO helpers for online stiffness tuning / readback
    bool Write_Sdo_U16(uint16_t slave_pos, uint16_t index, uint8_t subindex, uint16_t value);
    bool Write_Sdo_U32(uint16_t slave_pos, uint16_t index, uint8_t subindex, uint32_t value);
    bool Read_Sdo_U16(uint16_t slave_pos, uint16_t index, uint8_t subindex, uint16_t& value);
    bool Read_Sdo_U32(uint16_t slave_pos, uint16_t index, uint8_t subindex, uint32_t& value);
    bool Write_Axis_Object_U16(int axis, uint16_t base_index, uint8_t subindex, uint16_t value);
    bool Write_Axis_Object_U32(int axis, uint16_t base_index, uint8_t subindex, uint32_t value);
    bool Read_Axis_Object_U16(int axis, uint16_t base_index, uint8_t subindex, uint16_t& value);
    bool Read_Axis_Object_U32(int axis, uint16_t base_index, uint8_t subindex, uint32_t& value);
    bool Save_All_Params_By_Axis(int axis);

    void Apply_Shutdown_RT();

    static int32_t clamp_i64_to_i32(int64_t v);
};

#endif
