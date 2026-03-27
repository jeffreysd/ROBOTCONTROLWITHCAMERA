#include "ethercat.hpp"

#include <algorithm>
#include <iostream>
#include <sstream>
#include <iomanip>
#include <cstring>
#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <chrono>
#include <thread>
#include <mutex>

#include <unistd.h>
#include <pthread.h>
#include <sched.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <time.h>

#include "debug.hpp"

namespace
{

    static const int8_t kOpMode_CSP = 0x08; // Cyclic Synchronous Position
    static const uint32_t kInitStableCycles =
        (uint32_t)((1000000000ULL + (uint64_t)CYCLE_TIME - 1ULL) / (uint64_t)CYCLE_TIME);
    static const uint32_t kDiagWcBadSoftCycles =
        (uint32_t)((20000000ULL + (uint64_t)CYCLE_TIME - 1ULL) / (uint64_t)CYCLE_TIME); // 20ms
    static const uint32_t kDiagWcBadHardCycles =
        (uint32_t)((100000000ULL + (uint64_t)CYCLE_TIME - 1ULL) / (uint64_t)CYCLE_TIME); // 100ms
    static const uint32_t kDiagOpNotEnabledLongCycles =
        (uint32_t)((300000000ULL + (uint64_t)CYCLE_TIME - 1ULL) / (uint64_t)CYCLE_TIME); // 300ms
    static const int64_t kDiagRtLagSoftNs =
        (int64_t)std::max<uint64_t>(1000000ULL, 2ULL * (uint64_t)CYCLE_TIME); // max(1ms,2 cycles)
    static const int64_t kDiagRtLagHardNs =
        (int64_t)std::max<uint64_t>(3000000ULL, 5ULL * (uint64_t)CYCLE_TIME); // max(3ms,5 cycles)
    static const int32_t kDiagFollowingErrorSoftCounts = 1200;
    static const int32_t kDiagFollowingErrorHardCounts = 3500;

    inline bool sw_match(uint16_t sw, uint16_t mask, uint16_t value) { return (sw & mask) == value; }
    enum class Ds402State : uint8_t
    {
        NOT_READY = 0,
        SWITCH_ON_DISABLED,
        READY_TO_SWITCH_ON,
        SWITCHED_ON,
        OP_ENABLED,
        QUICK_STOP_ACTIVE,
        FAULT_REACTION_ACTIVE,
        FAULT,
        UNKNOWN
    };

    inline Ds402State ds402_state(uint16_t sw)
    {
        // 与 ethercat_fixed_v2 对齐的掩码规则：有些状态用 0x004F 更稳健
        if (sw_match(sw, 0x004F, 0x0000))
            return Ds402State::NOT_READY;
        if (sw_match(sw, 0x004F, 0x0040))
            return Ds402State::SWITCH_ON_DISABLED;
        if (sw_match(sw, 0x006F, 0x0021))
            return Ds402State::READY_TO_SWITCH_ON;
        if (sw_match(sw, 0x006F, 0x0023))
            return Ds402State::SWITCHED_ON;
        if (sw_match(sw, 0x006F, 0x0027))
            return Ds402State::OP_ENABLED;
        if (sw_match(sw, 0x006F, 0x0007))
            return Ds402State::QUICK_STOP_ACTIVE;
        if (sw_match(sw, 0x004F, 0x000F))
            return Ds402State::FAULT_REACTION_ACTIVE;
        if (sw_match(sw, 0x004F, 0x0008))
            return Ds402State::FAULT;
        return Ds402State::UNKNOWN;
    }

    inline uint16_t ds402_enable_cw(Ds402State st)
    {
        switch (st)
        {
        case Ds402State::SWITCH_ON_DISABLED:
            return 0x0006;
        case Ds402State::READY_TO_SWITCH_ON:
            return 0x0007;
        case Ds402State::SWITCHED_ON:
            return 0x000F;
        case Ds402State::OP_ENABLED:
            return 0x000F;
        case Ds402State::QUICK_STOP_ACTIVE:
            return 0x000F;
        default:
            return 0x0000;
        }
    }

    static inline uint64_t ts_to_ns(const timespec &ts)
    {
        return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
    }

    static inline void ts_add_ns(timespec &ts, int64_t add_ns)
    {
        ts.tv_nsec += add_ns;
        while (ts.tv_nsec >= 1000000000L)
        {
            ts.tv_nsec -= 1000000000L;
            ts.tv_sec += 1;
        }
        while (ts.tv_nsec < 0)
        {
            ts.tv_nsec += 1000000000L;
            ts.tv_sec -= 1;
        }
    }

    // SDO mailbox operations must be serialized in user-space.
    static std::mutex g_sdo_mailbox_mutex;
    static constexpr uint16_t kAxisObjectStride = 0x0800u;

    static inline std::string hex16(uint16_t v)
    {
        std::ostringstream oss;
        oss << "0x" << std::uppercase << std::hex << std::setw(4) << std::setfill('0') << (unsigned)v;
        return oss.str();
    }

    static inline std::string hex32(uint32_t v)
    {
        std::ostringstream oss;
        oss << "0x" << std::uppercase << std::hex << std::setw(8) << std::setfill('0')
            << static_cast<unsigned long>(v);
        return oss.str();
    }

    static inline bool axis_to_slave_and_local(int axis, uint16_t &slave_pos, uint16_t &local_axis)
    {
        if (axis < 0 || axis >= EtherCATMaster::AXES)
            return false;
        slave_pos = static_cast<uint16_t>(axis / MOTOR_PER_SLAVE);
        local_axis = static_cast<uint16_t>(axis % MOTOR_PER_SLAVE);
        return true;
    }

    static inline bool axis_to_object_index(int axis,
                                            uint16_t base_index,
                                            uint16_t &slave_pos,
                                            uint16_t &mapped_index)
    {
        uint16_t local_axis = 0;
        if (!axis_to_slave_and_local(axis, slave_pos, local_axis))
            return false;

        const uint32_t mapped = static_cast<uint32_t>(base_index) +
                                static_cast<uint32_t>(local_axis) * static_cast<uint32_t>(kAxisObjectStride);
        if (mapped > 0xFFFFu)
            return false;
        mapped_index = static_cast<uint16_t>(mapped);
        return true;
    }

} // namespace

// ========================= ctor/dtor =========================

EtherCATMaster::EtherCATMaster(std::vector<std::tuple<MotorOperationMode, int8_t, double, uint64_t, int64_t>> motor_params)
{
    if (motor_params.size() != (size_t)AXES)
    {
        OutPut_Error_Log("EtherCATMaster: motor_params size mismatch.");
        return;
    }

    for (int i = 0; i < AXES; ++i)
    {
        motor[i].Set_motor_operation_mode(std::get<0>(motor_params[i]));
        motor[i].Set_rotation_direction(std::get<1>(motor_params[i]));
        motor[i].Set_gear_ratio(std::get<2>(motor_params[i]));
        motor[i].Set_encoder_resolution(std::get<3>(motor_params[i]));
        motor[i].Set_motor_origin_encoder_value(std::get<4>(motor_params[i]));
    }
    // Default command limits: effectively unbounded until user sets them.
    for (int ax = 0; ax < AXES; ++ax)
    {
        cmd_vmax_[ax] = 1e9;
        cmd_amax_[ax] = 1e9;
        cmd_jmax_[ax] = 1e9;
        shaper_q_[ax] = 0.0;
        shaper_dq_[ax] = 0.0;
        shaper_ddq_[ax] = 0.0;
    }
    shaper_state_valid_ = false;

    master_ = ecrt_request_master(0);
    if (!master_)
    {
        OutPut_Error_Log("EtherCATMaster: request master failed.");
        return;
    }

    domain_ = ecrt_master_create_domain(master_);
    if (!domain_)
    {
        OutPut_Error_Log("EtherCATMaster: create domain failed.");
        return;
    }

    for (int i = 0; i < SLAVE_NUMBER; ++i)
    {
        sc_[i] = ecrt_master_slave_config(master_, 0, i, VENDOR_ID, PRODUCT_CODE);
        if (!sc_[i])
        {
            OutPut_Error_Log("EtherCATMaster: slave config failed.");
            return;
        }

        if (ecrt_slave_config_pdos(sc_[i], EC_END, slave_sync[i]))
        {
            OutPut_Error_Log("EtherCATMaster: config pdos failed.");
            return;
        }
    }

    if (ecrt_domain_reg_pdo_entry_list(domain_, domain_regs))
    {
        OutPut_Error_Log("EtherCATMaster: domain reg pdo entry list failed.");
        return;
    }

    // configure SYNC signals / Distributed Clocks (与 ethercat_fixed_v2 对齐)
    const uint32_t dc_shift = (SHIFT_TIME != 0) ? (uint32_t)SHIFT_TIME : (uint32_t)((CYCLE_TIME * 3ULL) / 4ULL);
    // 这个修改如果无效，要修改
    for (uint8_t i = 0; i < SLAVE_NUMBER; i++)
    {
        if (ecrt_slave_config_dc(sc_[i], 0x0300, CYCLE_TIME, /*SHIFT_TIME*/ dc_shift, 0, 0))
        {
            OutPut_Error_Log("EtherCATMaster: Slave " + std::to_string((int)i) + " DC config failed.");
            return;
        }
    }
    // 选择参考时钟
    ecrt_master_select_reference_clock(master_, sc_[0]);
    if (ecrt_master_activate(master_))
    {
        OutPut_Error_Log("EtherCATMaster: master activate failed.");
        return;
    }

    pdo_ = (PDOData *)ecrt_domain_data(domain_);
    if (!pdo_)
    {
        OutPut_Error_Log("EtherCATMaster: ecrt_domain_data failed.");
        return;
    }

    // RT priority (best-effort)
    struct sched_param param;
    std::memset(&param, 0, sizeof(param));
    param.sched_priority = 49;
    (void)sched_setscheduler(0, SCHED_FIFO, &param);
    (void)setpriority(PRIO_PROCESS, getpid(), -19);
    OutPut_Error_Log("EtherCATMaster: master realtime thread starting.");
    Start_RT();
    // 防御性：确保主线程保持 SCHED_OTHER，避免后续库/框架创建线程继承 RT 调度。
    struct sched_param sp0;
    std::memset(&sp0, 0, sizeof(sp0));
    (void)sched_setscheduler(0, SCHED_OTHER, &sp0);
}

EtherCATMaster::~EtherCATMaster()
{
    try
    {
        Disable_Motor_Safe();
    }
    catch (...)
    {
    }

    Stop_RT();

    if (master_)
    {
        ecrt_master_deactivate(master_);
        ecrt_release_master(master_);
        master_ = 0;
        domain_ = 0;
        pdo_ = 0;
    }
    munlockall();
}

// ========================= public =========================

bool EtherCATMaster::Get_move_complete_flag(void) { return move_complete_flag_.load(std::memory_order_relaxed); }
bool EtherCATMaster::Get_init_complete_flag(void) { return init_complete_flag_.load(std::memory_order_relaxed); }

bool EtherCATMaster::Get_Axis_Diag(std::array<AxisDiag, AXES> &out) const
{
    if (!Is_Process_Data_Ready())
        return false;
    for (int ax = 0; ax < AXES; ++ax)
    {
        out[ax].status_word = status_word_shadow_[ax].load(std::memory_order_relaxed);
        out[ax].mode_display = mode_disp_shadow_[ax].load(std::memory_order_relaxed);
        out[ax].error_code = error_code_shadow_[ax].load(std::memory_order_relaxed);
        out[ax].following_error = following_error_shadow_[ax].load(std::memory_order_relaxed);
        out[ax].actual_position_enc = actual_enc_shadow_[ax].load(std::memory_order_relaxed);
    }
    return true;
}

bool EtherCATMaster::Get_Comm_Fault_Diagnosis(CommFaultDiagnosis &out) const
{
    uint64_t s1 = 0;
    uint64_t s2 = 0;
    do
    {
        s1 = comm_diag_seq_.load(std::memory_order_acquire);
        if (s1 & 1ULL)
            continue;

        out.comm_fault_active = comm_diag_active_.load(std::memory_order_relaxed);
        out.drive_fault_active = comm_diag_drive_fault_.load(std::memory_order_relaxed);
        out.fault_axis = comm_diag_fault_axis_.load(std::memory_order_relaxed);
        out.status_word = comm_diag_status_word_.load(std::memory_order_relaxed);
        out.error_code = comm_diag_error_code_.load(std::memory_order_relaxed);
        out.following_error = comm_diag_following_error_.load(std::memory_order_relaxed);
        out.wc_bad_consec = wc_bad_consec_.load(std::memory_order_relaxed);
        out.op_not_enabled_consec = op_not_enabled_consec_.load(std::memory_order_relaxed);
        out.rt_cycle_lag_ns = rt_cycle_lag_ns_.load(std::memory_order_relaxed);
        out.rt_cycle_lag_max_ns = rt_cycle_lag_max_ns_.load(std::memory_order_relaxed);
        out.rt_overrun_total = rt_cycle_overrun_total_.load(std::memory_order_relaxed);
        out.cause = static_cast<CommFaultCause>(comm_diag_cause_.load(std::memory_order_relaxed));
        out.hw_score = comm_diag_hw_score_.load(std::memory_order_relaxed);
        out.sw_score = comm_diag_sw_score_.load(std::memory_order_relaxed);
        out.cause_flags = comm_diag_flags_.load(std::memory_order_relaxed);

        s2 = comm_diag_seq_.load(std::memory_order_acquire);
    } while (s1 != s2);

    out.update_seq = s2;
    return (s2 != 0ULL);
}

const char *EtherCATMaster::CommFaultCauseToString(CommFaultCause cause)
{
    switch (cause)
    {
    case CommFaultCause::none:
        return "none";
    case CommFaultCause::hardware:
        return "hardware";
    case CommFaultCause::program:
        return "program";
    case CommFaultCause::mixed:
        return "mixed";
    case CommFaultCause::unknown:
    default:
        return "unknown";
    }
}

void EtherCATMaster::Set_PP_Control_Options(bool, bool, bool, bool)
{
    // CSP 版本：为兼容上层保留接口，不改变行为
}

void EtherCATMaster::Start_Move(Eigen::MatrixXd target_theta)
{
    if (target_theta.rows() != AXES || target_theta.cols() <= 0)
    {
        OutPut_Error_Log("EtherCATMaster: Start_Move target_theta dimension invalid.");
        return;
    }

    std::lock_guard<std::mutex> lk(traj_mutex_);
    traj_q_ = target_theta;
    traj_step_ = 0;
    move_complete_flag_.store(false, std::memory_order_relaxed);

    rt_stream_enabled_.store(false, std::memory_order_relaxed);
    stream_has_target_.store(false, std::memory_order_relaxed);
}

Eigen::VectorXd EtherCATMaster::Get_Joint_Angle()
{
    Eigen::VectorXd angle;
    // Feedback should remain readable as long as PDO data is valid, even when
    // init_complete temporarily drops during DS402 re-enable transitions.
    if (!Is_Process_Data_Ready())
    {
        return angle;
    }

    angle.resize(AXES);
    for (int i = 0; i < AXES; ++i)
    {
        const int32_t enc = actual_enc_shadow_[i].load(std::memory_order_relaxed);
        angle[i] = motor[i].Calculate_output_shaft_radian(enc);
    }
    // angle[1]+=1.5707963267948966192313216916397514420985; //换机器人本体此行应删除
    return angle;
}

bool EtherCATMaster::Get_Joint_Angle_Inplace(Eigen::VectorXd& out)
{
    // RT path: only require valid process data, avoid false negatives when
    // init_complete toggles during transient recovery.
    if (!Is_Process_Data_Ready())
        return false;
    if (out.size() != AXES)
        return false; // do NOT resize here (RT-safe)

    for (int i = 0; i < AXES; ++i)
    {
        const int32_t enc = actual_enc_shadow_[i].load(std::memory_order_relaxed);
        out[i] = motor[i].Calculate_output_shaft_radian(enc);
    }
    return true;
}

bool EtherCATMaster::Calculate_all_motor_origin_encoder_value(std::vector<double> all_shaft_angle_rad)
{
    if ((int)all_shaft_angle_rad.size() != AXES)
    {
        OutPut_Error_Log("EtherCATMaster: origin angle size mismatch.");
        return false;
    }
    if (!Get_init_complete_flag())
    {
      //  OutPut_Error_Log("EtherCATMaster: not initialized.");
        return false;
    }

    for (int i = 0; i < AXES; ++i)
    {
        const int32_t enc = actual_enc_shadow_[i].load(std::memory_order_relaxed);
        motor[i].Calculate_And_Set_motor_origin_encoder_value(all_shaft_angle_rad[i], enc);
    }
    return true;
}

// ===== streaming / fault / shutdown (must keep) =====

void EtherCATMaster::Enable_RT_Streaming(bool enable)
{
    rt_stream_enabled_.store(enable, std::memory_order_relaxed);
    if (!enable)
        stream_has_target_.store(false, std::memory_order_relaxed);
}

void EtherCATMaster::Set_Safety_Hold(bool hold)
{
    safety_hold_.store(hold, std::memory_order_relaxed);
    if (hold)
    {
        // While in safety hold, ignore streamed targets and keep CSP command path quiescent.
        rt_stream_enabled_.store(false, std::memory_order_relaxed);
        stream_has_target_.store(false, std::memory_order_relaxed);
    }
}

void EtherCATMaster::Set_Joint_Command_Limits(const Eigen::VectorXd &vmax, const Eigen::VectorXd &amax, const Eigen::VectorXd &jmax)
{
    if (vmax.size() == AXES)
    {
        for (int ax = 0; ax < AXES; ++ax)
            cmd_vmax_[ax] = std::max(0.0, (double)vmax[ax]);
    }
    if (amax.size() == AXES)
    {
        for (int ax = 0; ax < AXES; ++ax)
            cmd_amax_[ax] = std::max(0.0, (double)amax[ax]);
    }
    if (jmax.size() == AXES)
    {
        for (int ax = 0; ax < AXES; ++ax)
            cmd_jmax_[ax] = std::max(0.0, (double)jmax[ax]);
    }
    // Re-init shaping state on next RT cycle to avoid a jump.
    shaper_reset_pending_.store(true, std::memory_order_release);
}

void EtherCATMaster::Enable_Command_Shaper(bool enable)
{
    shaper_enabled_.store(enable, std::memory_order_release);
    // Always reset to actual on enabling to avoid discontinuity.
    if (enable)
        shaper_reset_pending_.store(true, std::memory_order_release);
}

void EtherCATMaster::Set_Target_Joint_Position(const Eigen::VectorXd &q_cmd)
{
    if (q_cmd.size() != AXES)
        return;

    int32_t tmp[AXES];
    for (int i = 0; i < AXES; ++i)
    {
        const double v = q_cmd[i];
        if (!std::isfinite(v))
            return;
        const int64_t enc64 = motor[i].Calculate_Target_Encoder_Value(v);
        tmp[i] = clamp_i64_to_i32(enc64);
    }

    stream_seq_.fetch_add(1, std::memory_order_acq_rel); // odd
    for (int i = 0; i < AXES; ++i)
        stream_target_enc_[i] = tmp[i];
    stream_seq_.fetch_add(1, std::memory_order_release); // even

    stream_has_target_.store(true, std::memory_order_release);
}

void EtherCATMaster::Set_Target_Deadband_Counts(int counts)
{
    if (counts < 0)
        counts = 0;
    if (counts > 1000)
        counts = 1000; // sanity
    target_deadband_counts_.store(counts, std::memory_order_relaxed);
}

int EtherCATMaster::Get_Target_Deadband_Counts() const
{
    return target_deadband_counts_.load(std::memory_order_relaxed);
}

const char *EtherCATMaster::Get_Patch_Version() const
{
    return "2026-03-27-comm-diagnosis-v1";
}

bool EtherCATMaster::Has_Fault() const
{
    if (!Is_Process_Data_Ready())
        return false;
    return fault_active_.load(std::memory_order_relaxed);
}

void EtherCATMaster::Request_Shutdown()
{
    shutdown_complete_.store(false, std::memory_order_relaxed);
    shutdown_good_cycles_ = 0;
    shutdown_requested_.store(true, std::memory_order_relaxed);

    rt_stream_enabled_.store(false, std::memory_order_relaxed);
    stream_has_target_.store(false, std::memory_order_relaxed);
    move_complete_flag_.store(true, std::memory_order_relaxed);
}

void EtherCATMaster::Disable_Motor_Safe()
{
    if (!running_.load(std::memory_order_relaxed))
        return;

    Request_Shutdown();

    const std::chrono::steady_clock::time_point t0 = std::chrono::steady_clock::now();
    while (!shutdown_complete_.load(std::memory_order_relaxed))
    {
        if (std::chrono::steady_clock::now() - t0 > std::chrono::seconds(2))
            break;
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
}

bool EtherCATMaster::Write_Sdo_U16(uint16_t slave_pos, uint16_t index, uint8_t subindex, uint16_t value)
{
    if (!master_)
    {
        OutPut_Error_Log("EtherCATMaster: Write_Sdo_U16 master is null.");
        return false;
    }

    const uint8_t data[2] = {
        static_cast<uint8_t>(value & 0xFFu),
        static_cast<uint8_t>((value >> 8) & 0xFFu)};

    uint32_t abort_code = 0;
    int ret = 0;
    {
        std::lock_guard<std::mutex> lk(g_sdo_mailbox_mutex);
        ret = ecrt_master_sdo_download(master_, slave_pos, index, subindex, data, sizeof(data), &abort_code);
    }

    if (ret != 0 || abort_code != 0u)
    {
        OutPut_Error_Log("EtherCATMaster: Write_Sdo_U16 failed slave=" + std::to_string((int)slave_pos) +
                         " idx=" + hex16(index) +
                         " sub=" + std::to_string((int)subindex) +
                         " value=" + std::to_string((unsigned)value) +
                         " ret=" + std::to_string(ret) +
                         " abort=" + hex32(abort_code));
        return false;
    }
    return true;
}

bool EtherCATMaster::Write_Sdo_U32(uint16_t slave_pos, uint16_t index, uint8_t subindex, uint32_t value)
{
    if (!master_)
    {
        OutPut_Error_Log("EtherCATMaster: Write_Sdo_U32 master is null.");
        return false;
    }

    const uint8_t data[4] = {
        static_cast<uint8_t>(value & 0xFFu),
        static_cast<uint8_t>((value >> 8) & 0xFFu),
        static_cast<uint8_t>((value >> 16) & 0xFFu),
        static_cast<uint8_t>((value >> 24) & 0xFFu)};

    uint32_t abort_code = 0;
    int ret = 0;
    {
        std::lock_guard<std::mutex> lk(g_sdo_mailbox_mutex);
        ret = ecrt_master_sdo_download(master_, slave_pos, index, subindex, data, sizeof(data), &abort_code);
    }

    if (ret != 0 || abort_code != 0u)
    {
        OutPut_Error_Log("EtherCATMaster: Write_Sdo_U32 failed slave=" + std::to_string((int)slave_pos) +
                         " idx=" + hex16(index) +
                         " sub=" + std::to_string((int)subindex) +
                         " value=" + std::to_string((unsigned long)value) +
                         " ret=" + std::to_string(ret) +
                         " abort=" + hex32(abort_code));
        return false;
    }
    return true;
}

bool EtherCATMaster::Read_Sdo_U16(uint16_t slave_pos, uint16_t index, uint8_t subindex, uint16_t &value)
{
    if (!master_)
    {
        OutPut_Error_Log("EtherCATMaster: Read_Sdo_U16 master is null.");
        return false;
    }

    uint8_t data[2] = {0, 0};
    size_t result_size = 0;
    uint32_t abort_code = 0;
    int ret = 0;
    {
        std::lock_guard<std::mutex> lk(g_sdo_mailbox_mutex);
        ret = ecrt_master_sdo_upload(master_, slave_pos, index, subindex, data, sizeof(data), &result_size, &abort_code);
    }

    if (ret != 0 || abort_code != 0u || result_size < sizeof(data))
    {
        OutPut_Error_Log("EtherCATMaster: Read_Sdo_U16 failed slave=" + std::to_string((int)slave_pos) +
                         " idx=" + hex16(index) +
                         " sub=" + std::to_string((int)subindex) +
                         " ret=" + std::to_string(ret) +
                         " abort=" + hex32(abort_code) +
                         " size=" + std::to_string((unsigned long)result_size));
        return false;
    }

    value = static_cast<uint16_t>(data[0]) |
            (static_cast<uint16_t>(data[1]) << 8);
    return true;
}

bool EtherCATMaster::Read_Sdo_U32(uint16_t slave_pos, uint16_t index, uint8_t subindex, uint32_t &value)
{
    if (!master_)
    {
        OutPut_Error_Log("EtherCATMaster: Read_Sdo_U32 master is null.");
        return false;
    }

    uint8_t data[4] = {0, 0, 0, 0};
    size_t result_size = 0;
    uint32_t abort_code = 0;
    int ret = 0;
    {
        std::lock_guard<std::mutex> lk(g_sdo_mailbox_mutex);
        ret = ecrt_master_sdo_upload(master_, slave_pos, index, subindex, data, sizeof(data), &result_size, &abort_code);
    }

    if (ret != 0 || abort_code != 0u || result_size < sizeof(data))
    {
        OutPut_Error_Log("EtherCATMaster: Read_Sdo_U32 failed slave=" + std::to_string((int)slave_pos) +
                         " idx=" + hex16(index) +
                         " sub=" + std::to_string((int)subindex) +
                         " ret=" + std::to_string(ret) +
                         " abort=" + hex32(abort_code) +
                         " size=" + std::to_string((unsigned long)result_size));
        return false;
    }

    value = static_cast<uint32_t>(data[0]) |
            (static_cast<uint32_t>(data[1]) << 8) |
            (static_cast<uint32_t>(data[2]) << 16) |
            (static_cast<uint32_t>(data[3]) << 24);
    return true;
}

bool EtherCATMaster::Write_Axis_Object_U16(int axis, uint16_t base_index, uint8_t subindex, uint16_t value)
{
    uint16_t slave_pos = 0;
    uint16_t mapped_index = 0;
    if (!axis_to_object_index(axis, base_index, slave_pos, mapped_index))
    {
        OutPut_Error_Log("EtherCATMaster: Write_Axis_Object_U16 axis/index map failed. axis=" + std::to_string(axis) +
                         " base_idx=" + hex16(base_index));
        return false;
    }
    return Write_Sdo_U16(slave_pos, mapped_index, subindex, value);
}

bool EtherCATMaster::Write_Axis_Object_U32(int axis, uint16_t base_index, uint8_t subindex, uint32_t value)
{
    uint16_t slave_pos = 0;
    uint16_t mapped_index = 0;
    if (!axis_to_object_index(axis, base_index, slave_pos, mapped_index))
    {
        OutPut_Error_Log("EtherCATMaster: Write_Axis_Object_U32 axis/index map failed. axis=" + std::to_string(axis) +
                         " base_idx=" + hex16(base_index));
        return false;
    }
    return Write_Sdo_U32(slave_pos, mapped_index, subindex, value);
}

bool EtherCATMaster::Read_Axis_Object_U16(int axis, uint16_t base_index, uint8_t subindex, uint16_t &value)
{
    uint16_t slave_pos = 0;
    uint16_t mapped_index = 0;
    if (!axis_to_object_index(axis, base_index, slave_pos, mapped_index))
    {
        OutPut_Error_Log("EtherCATMaster: Read_Axis_Object_U16 axis/index map failed. axis=" + std::to_string(axis) +
                         " base_idx=" + hex16(base_index));
        return false;
    }
    return Read_Sdo_U16(slave_pos, mapped_index, subindex, value);
}

bool EtherCATMaster::Read_Axis_Object_U32(int axis, uint16_t base_index, uint8_t subindex, uint32_t &value)
{
    uint16_t slave_pos = 0;
    uint16_t mapped_index = 0;
    if (!axis_to_object_index(axis, base_index, slave_pos, mapped_index))
    {
        OutPut_Error_Log("EtherCATMaster: Read_Axis_Object_U32 axis/index map failed. axis=" + std::to_string(axis) +
                         " base_idx=" + hex16(base_index));
        return false;
    }
    return Read_Sdo_U32(slave_pos, mapped_index, subindex, value);
}

bool EtherCATMaster::Save_All_Params_By_Axis(int axis)
{
    uint16_t slave_pos = 0;
    uint16_t local_axis = 0;
    if (!axis_to_slave_and_local(axis, slave_pos, local_axis))
    {
        OutPut_Error_Log("EtherCATMaster: Save_All_Params_By_Axis axis invalid. axis=" + std::to_string(axis));
        return false;
    }
    (void)local_axis;
    // CiA-301 0x1010:1 "save" = 0x65766173 ('s','a','v','e').
    return Write_Sdo_U32(slave_pos, 0x1010u, 0x01u, 0x65766173u);
}

bool EtherCATMaster::Set_Axis_Manual_Stiffness_Mode(int axis, bool save_to_eeprom)
{
    // 0x21C6 Byte0 = 0x02 -> manual stiffness mode.
    if (!Write_Axis_Object_U32(axis, 0x21C6u, 0x00u, 0x00000002u))
        return false;

    if (save_to_eeprom && !Save_All_Params_By_Axis(axis))
        return false;

    return true;
}

bool EtherCATMaster::Set_Axis_Manual_Stiffness_Online(
    int axis,
    uint16_t pos_stiff_gain,
    uint16_t vel_stiff_gain,
    uint32_t vel_int_time_us,
    int profile_no,
    bool save_to_eeprom)
{
    if (axis < 0 || axis >= AXES)
    {
        OutPut_Error_Log("EtherCATMaster: Set_Axis_Manual_Stiffness_Online axis invalid.");
        return false;
    }
    if (profile_no != 1 && profile_no != 2)
    {
        OutPut_Error_Log("EtherCATMaster: Set_Axis_Manual_Stiffness_Online profile_no must be 1 or 2.");
        return false;
    }
    if (vel_int_time_us < 125u || vel_int_time_us > 1000000u)
    {
        OutPut_Error_Log("EtherCATMaster: Set_Axis_Manual_Stiffness_Online vel_int_time_us out of range.");
        return false;
    }

    const uint16_t idx_pos = (profile_no == 1) ? 0x21C8u : 0x21C9u;
    const uint16_t idx_vel = (profile_no == 1) ? 0x21CAu : 0x21CBu;
    const uint16_t idx_ti = (profile_no == 1) ? 0x2166u : 0x2168u;

    if (!Write_Axis_Object_U16(axis, idx_pos, 0x00u, pos_stiff_gain))
        return false;
    if (!Write_Axis_Object_U16(axis, idx_vel, 0x00u, vel_stiff_gain))
        return false;
    if (!Write_Axis_Object_U32(axis, idx_ti, 0x00u, vel_int_time_us))
        return false;

    if (save_to_eeprom && !Save_All_Params_By_Axis(axis))
        return false;

    return true;
}

bool EtherCATMaster::Set_All_Axes_Manual_Stiffness_Online(
    const std::array<uint16_t, AXES> &pos_stiff_gain,
    const std::array<uint16_t, AXES> &vel_stiff_gain,
    const std::array<uint32_t, AXES> &vel_int_time_us,
    int profile_no,
    bool save_to_eeprom)
{
    for (int axis = 0; axis < AXES; ++axis)
    {
        if (!Set_Axis_Manual_Stiffness_Online(axis,
                                               pos_stiff_gain[axis],
                                               vel_stiff_gain[axis],
                                               vel_int_time_us[axis],
                                               profile_no,
                                               false))
            return false;
    }

    if (save_to_eeprom)
    {
        for (int axis = 0; axis < AXES; axis += MOTOR_PER_SLAVE)
        {
            if (!Save_All_Params_By_Axis(axis))
                return false;
        }
    }

    return true;
}

bool EtherCATMaster::Get_Axis_Manual_Stiffness_Params(int axis, AxisManualStiffnessParams &out)
{
    if (axis < 0 || axis >= AXES)
    {
        OutPut_Error_Log("EtherCATMaster: Get_Axis_Manual_Stiffness_Params axis invalid.");
        return false;
    }

    AxisManualStiffnessParams tmp{};
    if (!Read_Axis_Object_U32(axis, 0x21C6u, 0x00u, tmp.regulator_basic_control_raw))
        return false;
    if (!Read_Axis_Object_U16(axis, 0x21C8u, 0x00u, tmp.pos_stiff_gain_1))
        return false;
    if (!Read_Axis_Object_U16(axis, 0x21C9u, 0x00u, tmp.pos_stiff_gain_2))
        return false;
    if (!Read_Axis_Object_U16(axis, 0x21CAu, 0x00u, tmp.vel_stiff_gain_1))
        return false;
    if (!Read_Axis_Object_U16(axis, 0x21CBu, 0x00u, tmp.vel_stiff_gain_2))
        return false;
    if (!Read_Axis_Object_U32(axis, 0x2166u, 0x00u, tmp.vel_int_time_us_1))
        return false;
    if (!Read_Axis_Object_U32(axis, 0x2168u, 0x00u, tmp.vel_int_time_us_2))
        return false;

    out = tmp;
    return true;
}

bool EtherCATMaster::Get_All_Axes_Manual_Stiffness_Params(std::array<AxisManualStiffnessParams, AXES> &out)
{
    for (int axis = 0; axis < AXES; ++axis)
    {
        if (!Get_Axis_Manual_Stiffness_Params(axis, out[axis]))
            return false;
    }
    return true;
}

bool EtherCATMaster::Apply_Online_Stiffness_Profile(
    const std::array<uint16_t, AXES> &pos_stiff_gain,
    const std::array<uint16_t, AXES> &vel_stiff_gain,
    const std::array<uint32_t, AXES> &vel_int_time_us,
    int profile_no,
    bool enable_manual_mode,
    bool save_to_eeprom,
    bool verify_readback,
    std::array<AxisManualStiffnessParams, AXES> *readback_out)
{
    if (profile_no != 1 && profile_no != 2)
    {
        OutPut_Error_Log("EtherCATMaster: Apply_Online_Stiffness_Profile profile_no must be 1 or 2.");
        return false;
    }

    if (enable_manual_mode)
    {
        for (int axis = 0; axis < AXES; ++axis)
        {
            if (!Set_Axis_Manual_Stiffness_Mode(axis, false))
                return false;
        }
    }

    if (!Set_All_Axes_Manual_Stiffness_Online(pos_stiff_gain,
                                               vel_stiff_gain,
                                               vel_int_time_us,
                                               profile_no,
                                               save_to_eeprom))
        return false;

    if (verify_readback || readback_out != nullptr)
    {
        std::array<AxisManualStiffnessParams, AXES> rb{};
        if (!Get_All_Axes_Manual_Stiffness_Params(rb))
            return false;

        if (verify_readback)
        {
            for (int axis = 0; axis < AXES; ++axis)
            {
                const uint16_t rb_pos = (profile_no == 1) ? rb[axis].pos_stiff_gain_1 : rb[axis].pos_stiff_gain_2;
                const uint16_t rb_vel = (profile_no == 1) ? rb[axis].vel_stiff_gain_1 : rb[axis].vel_stiff_gain_2;
                const uint32_t rb_ti = (profile_no == 1) ? rb[axis].vel_int_time_us_1 : rb[axis].vel_int_time_us_2;
                if (rb_pos != pos_stiff_gain[axis] ||
                    rb_vel != vel_stiff_gain[axis] ||
                    rb_ti != vel_int_time_us[axis])
                {
                    OutPut_Error_Log("EtherCATMaster: Apply_Online_Stiffness_Profile readback mismatch axis=" +
                                     std::to_string(axis) +
                                     " expect(pos,vel,ti)=(" + std::to_string(pos_stiff_gain[axis]) + "," +
                                     std::to_string(vel_stiff_gain[axis]) + "," +
                                     std::to_string((unsigned long)vel_int_time_us[axis]) + ")" +
                                     " actual=(" + std::to_string(rb_pos) + "," +
                                     std::to_string(rb_vel) + "," +
                                     std::to_string((unsigned long)rb_ti) + ")");
                    return false;
                }
            }
        }

        if (readback_out != nullptr)
            *readback_out = rb;
    }

    return true;
}

// ========================= RT start/stop =========================

void EtherCATMaster::Start_RT()
{
    bool expected = false;
    if (!running_.compare_exchange_strong(expected, true))
        return;

    rt_thread_ = std::thread(&EtherCATMaster::Cyclic_Task, this);
    OutPut_Error_Log("EtherCATMaster: master realtime thread started.");
    struct sched_param param;
    std::memset(&param, 0, sizeof(param));
    param.sched_priority = 80;
    const int sched_rc = pthread_setschedparam(rt_thread_.native_handle(), SCHED_FIFO, &param);
    if (sched_rc != 0)
    {
        std::cerr << "[EtherCAT RT] warning: pthread_setschedparam(SCHED_FIFO,80) failed: "
                  << std::strerror(sched_rc)
                  << " (run with CAP_SYS_NICE/root for hard realtime)" << std::endl;
    }
    (void)pthread_setname_np(rt_thread_.native_handle(), "ecat_rt");

    int cpu_req = rt_cpu_id_.load(std::memory_order_relaxed);
    if (cpu_req < 0)
    {
        if (const char* raw = std::getenv("ECAT_RT_CPU"))
        {
            try { cpu_req = std::stoi(std::string(raw)); } catch (...) { cpu_req = -1; }
        }
    }
    const unsigned hc = std::thread::hardware_concurrency();
    if (hc > 0)
    {
        if (cpu_req < 0)
            cpu_req = (int)hc - 1;
        cpu_req = std::max(0, std::min(cpu_req, (int)hc - 1));
    }
    if (cpu_req >= 0 && cpu_req < CPU_SETSIZE)
    {
        cpu_set_t cpuset;
        CPU_ZERO(&cpuset);
        CPU_SET(cpu_req, &cpuset);
        const int aff_rc = pthread_setaffinity_np(rt_thread_.native_handle(), sizeof(cpu_set_t), &cpuset);
        if (aff_rc == 0)
            std::cout << "[EtherCAT RT] cpu_affinity=" << cpu_req << "\n";
        else
            std::cerr << "[EtherCAT RT] warning: pthread_setaffinity_np failed: "
                      << std::strerror(aff_rc) << std::endl;
    }
}
void EtherCATMaster::Set_RT_CPU_Affinity(int cpu_id)
{
    rt_cpu_id_.store(cpu_id, std::memory_order_relaxed);
    if (!rt_thread_.joinable())
        return;

    int req = cpu_id;
    const unsigned hc = std::thread::hardware_concurrency();
    if (hc > 0)
    {
        if (req < 0)
            req = (int)hc - 1;
        req = std::max(0, std::min(req, (int)hc - 1));
    }
    if (req >= 0 && req < CPU_SETSIZE)
    {
        cpu_set_t cpuset;
        CPU_ZERO(&cpuset);
        CPU_SET(req, &cpuset);
        (void)pthread_setaffinity_np(rt_thread_.native_handle(), sizeof(cpu_set_t), &cpuset);
    }
}
void EtherCATMaster::Stop_RT()
{
    running_.store(false, std::memory_order_relaxed);
    if (rt_thread_.joinable())
        rt_thread_.join();
}

// ========================= RT helpers =========================

void EtherCATMaster::Update_Pdo_Ready_Latch(const ec_domain_state_t &ds)
{
    const bool wc_complete = (ds.wc_state == EC_WC_COMPLETE) && (ds.working_counter > 0);

    if (wc_complete)
    {
        wc_bad_consec_.store(0, std::memory_order_relaxed);
        uint32_t good = op_good_cycles_.load(std::memory_order_relaxed);
        if (good < 0xFFFFFFFFu)
            ++good;
        op_good_cycles_.store(good, std::memory_order_relaxed);

        if (!pdo_ready_latched_.load(std::memory_order_relaxed) && good >= kPdoReadyCycles)
            pdo_ready_latched_.store(true, std::memory_order_relaxed);
    }
    else
    {
        op_good_cycles_.store(0, std::memory_order_relaxed);
        uint32_t bad = wc_bad_consec_.load(std::memory_order_relaxed);
        if (bad < 0xFFFFFFFFu)
            ++bad;
        wc_bad_consec_.store(bad, std::memory_order_relaxed);

        if (pdo_ready_latched_.load(std::memory_order_relaxed) && bad >= kPdoClearBadCycles)
            pdo_ready_latched_.store(false, std::memory_order_relaxed);
    }
}

void EtherCATMaster::Update_Shadow_Feedback()
{
    if (!pdo_)
        return;
    for (int si = 0; si < SLAVE_NUMBER; ++si)
    {
        for (int mi = 0; mi < MOTOR_PER_SLAVE; ++mi)
        {
            const int ax = si * MOTOR_PER_SLAVE + mi;
            const auto &sens = pdo_->slave[si].sensor[mi];

            actual_enc_shadow_[ax].store(sens.acutal_position_value, std::memory_order_relaxed);
            status_word_shadow_[ax].store(sens.status_word, std::memory_order_relaxed);
            mode_disp_shadow_[ax].store((int8_t)sens.current_operation_mode, std::memory_order_relaxed);
            error_code_shadow_[ax].store(sens.error_code, std::memory_order_relaxed);
            following_error_shadow_[ax].store(sens.following_error_actual_value, std::memory_order_relaxed);
        }
    }
}

void EtherCATMaster::Update_Fault_Flag_RT()
{
    bool drive_fault = false;
    int first_fault_axis = -1;
    uint16_t fault_sw = 0;
    uint16_t fault_ec = 0;
    int32_t fault_fe = 0;

    for (int si = 0; si < SLAVE_NUMBER; ++si)
    {
        for (int mi = 0; mi < MOTOR_PER_SLAVE; ++mi)
        {
            const uint16_t sw = pdo_->slave[si].sensor[mi].status_word;
            const uint16_t ec = pdo_->slave[si].sensor[mi].error_code;
            const int32_t fe = pdo_->slave[si].sensor[mi].following_error_actual_value;
            const Ds402State st = ds402_state(sw);
            if (st == Ds402State::FAULT || st == Ds402State::FAULT_REACTION_ACTIVE)
            {
                drive_fault = true;
                if (first_fault_axis < 0)
                {
                    first_fault_axis = si * MOTOR_PER_SLAVE + mi;
                    fault_sw = sw;
                    fault_ec = ec;
                    fault_fe = fe;
                }
                break;
            }
        }
        if (drive_fault)
            break;
    }

    fault_active_.store(drive_fault, std::memory_order_relaxed);
    last_fault_axis_.store(first_fault_axis, std::memory_order_relaxed);

    const uint32_t wc_bad = wc_bad_consec_.load(std::memory_order_relaxed);
    const bool pdo_ready = pdo_ready_latched_.load(std::memory_order_relaxed);
    const uint32_t op_not_enabled = op_not_enabled_consec_.load(std::memory_order_relaxed);
    const int64_t cycle_lag_ns = rt_cycle_lag_ns_.load(std::memory_order_relaxed);
    const int64_t cycle_lag_max_ns = rt_cycle_lag_max_ns_.load(std::memory_order_relaxed);

    const bool wc_drop_soft = (wc_bad >= kDiagWcBadSoftCycles);
    const bool wc_drop_hard = (wc_bad >= kDiagWcBadHardCycles);
    const bool op_not_enabled_long = pdo_ready && (op_not_enabled >= kDiagOpNotEnabledLongCycles);
    const bool lag_spike_soft = (cycle_lag_ns >= kDiagRtLagSoftNs);
    const bool lag_spike_hard = (cycle_lag_ns >= kDiagRtLagHardNs);

    uint32_t hw_score = 0;
    uint32_t sw_score = 0;
    uint32_t flags = 0;

    if (wc_drop_soft)
    {
        flags |= kCommDiagFlagWcDrop;
        hw_score += wc_drop_hard ? 4u : 2u;
    }
    if (!pdo_ready && wc_drop_soft)
    {
        flags |= kCommDiagFlagPdoNotReady;
        hw_score += 1u;
    }
    if (op_not_enabled_long)
    {
        flags |= kCommDiagFlagOpNotEnabledLong;
        hw_score += 1u;
    }
    if (lag_spike_soft)
    {
        flags |= kCommDiagFlagRtLagSpike;
        sw_score += lag_spike_hard ? 3u : 1u;
    }
    if (cycle_lag_max_ns >= (2 * kDiagRtLagHardNs))
    {
        sw_score += 1u;
    }

    if (drive_fault)
    {
        flags |= kCommDiagFlagDs402Fault;
        if (fault_ec != 0u)
        {
            flags |= kCommDiagFlagDriveErrorCode;
            hw_score += 2u;
        }
        const int64_t fe_abs = std::llabs((long long)fault_fe);
        if (fe_abs >= (int64_t)kDiagFollowingErrorSoftCounts)
        {
            flags |= kCommDiagFlagFollowingErrorLarge;
            if (fault_ec == 0u && !wc_drop_soft)
                sw_score += (fe_abs >= (int64_t)kDiagFollowingErrorHardCounts) ? 3u : 1u;
            else
                hw_score += 1u;
        }
        if (fault_ec == 0u && !wc_drop_soft && !lag_spike_soft)
            sw_score += 1u;
    }

    const bool comm_fault_active = drive_fault || wc_drop_soft || op_not_enabled_long;
    CommFaultCause cause = CommFaultCause::none;
    if (comm_fault_active)
    {
        if (hw_score == 0u && sw_score == 0u)
            cause = CommFaultCause::unknown;
        else if (hw_score >= sw_score + 2u)
            cause = CommFaultCause::hardware;
        else if (sw_score >= hw_score + 2u)
            cause = CommFaultCause::program;
        else if (hw_score > 0u && sw_score > 0u)
            cause = CommFaultCause::mixed;
        else
            cause = CommFaultCause::unknown;
    }

    comm_diag_seq_.fetch_add(1, std::memory_order_acq_rel); // odd: writing
    comm_diag_active_.store(comm_fault_active, std::memory_order_relaxed);
    comm_diag_drive_fault_.store(drive_fault, std::memory_order_relaxed);
    comm_diag_fault_axis_.store(first_fault_axis, std::memory_order_relaxed);
    comm_diag_status_word_.store(fault_sw, std::memory_order_relaxed);
    comm_diag_error_code_.store(fault_ec, std::memory_order_relaxed);
    comm_diag_following_error_.store(fault_fe, std::memory_order_relaxed);
    comm_diag_cause_.store((int)cause, std::memory_order_relaxed);
    comm_diag_hw_score_.store(hw_score, std::memory_order_relaxed);
    comm_diag_sw_score_.store(sw_score, std::memory_order_relaxed);
    comm_diag_flags_.store(flags, std::memory_order_relaxed);
    comm_diag_seq_.fetch_add(1, std::memory_order_release); // even: stable
}

void EtherCATMaster::Enable_Motor_RT_CSP()
{
    if (!pdo_)
        return;

    bool all_op_enabled = true;
    bool any_fault = false;

    static bool fault_reset_sent[SLAVE_NUMBER][MOTOR_PER_SLAVE] = {};
    static uint64_t fault_reset_t_ns[SLAVE_NUMBER][MOTOR_PER_SLAVE] = {};

    timespec ts_now;
    clock_gettime(CLOCK_MONOTONIC, &ts_now);
    const uint64_t now_ns = ts_to_ns(ts_now);
    const bool process_ready = Is_Process_Data_Ready();

    for (int si = 0; si < SLAVE_NUMBER; ++si)
    {
        for (int mi = 0; mi < MOTOR_PER_SLAVE; ++mi)
        {
            auto &ctrl = pdo_->slave[si].control[mi];
            auto &sens = pdo_->slave[si].sensor[mi];

            // 关键：持续写 CSP 模式（6060）
            ctrl.target_operation_mode = kOpMode_CSP;

            // 关键：使能阶段把目标钉在当前位置，避免 enable 后跳变
            ctrl.target_position = sens.acutal_position_value;
            last_sent_target_enc_[si * MOTOR_PER_SLAVE + mi] = ctrl.target_position;
            last_sent_target_valid_[si * MOTOR_PER_SLAVE + mi] = 1;

            const Ds402State st = ds402_state(sens.status_word);
            uint16_t cw = 0x0000;

            if (!process_ready)
            {
                all_op_enabled = false;
                ctrl.control_word = 0x0006;
                continue;
            }

            if (st == Ds402State::FAULT)
            {
                any_fault = true;
                all_op_enabled = false;

                // fault reset pulse (50ms)
                if (!fault_reset_sent[si][mi])
                {
                    cw = 0x0080;
                    fault_reset_sent[si][mi] = true;
                    fault_reset_t_ns[si][mi] = now_ns;
                }
                else
                {
                    cw = ((now_ns - fault_reset_t_ns[si][mi]) >= 50ULL * 1000ULL * 1000ULL) ? 0x0006 : 0x0080;
                }
            }
            else if (st == Ds402State::FAULT_REACTION_ACTIVE)
            {
                any_fault = true;
                all_op_enabled = false;
                cw = 0x0000;
                fault_reset_sent[si][mi] = false;
            }
            else
            {
                fault_reset_sent[si][mi] = false;
                cw = ds402_enable_cw(st);
                const bool mode_ready = (sens.current_operation_mode == kOpMode_CSP);
                if (st != Ds402State::OP_ENABLED || !mode_ready)
                    all_op_enabled = false;
            }

            ctrl.control_word = cw;
        }
    }

    if (all_op_enabled && !any_fault && process_ready)
    {
        uint32_t stable = op_enabled_stable_cycles_.load(std::memory_order_relaxed);
        if (stable < 0xFFFFFFFFu)
            ++stable;
        op_enabled_stable_cycles_.store(stable, std::memory_order_relaxed);
        op_not_enabled_consec_.store(0, std::memory_order_relaxed);
        if (stable >= kInitStableCycles)
            init_complete_flag_.store(true, std::memory_order_relaxed);
    }
    else
    {
        op_enabled_stable_cycles_.store(0, std::memory_order_relaxed);
        op_not_enabled_consec_.store(0, std::memory_order_relaxed);
        init_complete_flag_.store(false, std::memory_order_relaxed);
    }
}

void EtherCATMaster::Apply_Targets_RT_CSP(bool has_target, const int32_t *enc_targets)
{
    if (!pdo_)
        return;

    const bool use_shaper = shaper_enabled_.load(std::memory_order_relaxed);
    const double dt = (double)CYCLE_TIME * 1e-9;
    const double dt_safe = (dt > 1e-9) ? dt : 1e-9;
    const bool process_ready = Is_Process_Data_Ready();
    bool all_axes_oe = process_ready;

    // Lazy init / reset: align shaper state with actual feedback to avoid any jump.
    if (use_shaper && (shaper_reset_pending_.load(std::memory_order_relaxed) || !shaper_state_valid_))
    {
        for (int si = 0; si < SLAVE_NUMBER; ++si)
        {
            for (int mi = 0; mi < MOTOR_PER_SLAVE; ++mi)
            {
                const int ax = si * MOTOR_PER_SLAVE + mi;
                const auto &sens = pdo_->slave[si].sensor[mi];
                const int32_t enc = sens.acutal_position_value;
                shaper_q_[ax] = motor[ax].Calculate_output_shaft_radian(enc);
                shaper_dq_[ax] = 0.0;
                shaper_ddq_[ax] = 0.0;
            }
        }
        shaper_state_valid_ = true;
        shaper_reset_pending_.store(false, std::memory_order_relaxed);
    }

    for (int si = 0; si < SLAVE_NUMBER; ++si)
    {
        for (int mi = 0; mi < MOTOR_PER_SLAVE; ++mi)
        {
            const int ax = si * MOTOR_PER_SLAVE + mi;
            auto &ctrl = pdo_->slave[si].control[mi];
            auto &sens = pdo_->slave[si].sensor[mi];

            ctrl.target_operation_mode = kOpMode_CSP;
            const Ds402State st = ds402_state(sens.status_word);
            const bool mode_ready = (sens.current_operation_mode == kOpMode_CSP);
            const bool axis_oe = process_ready && mode_ready && (st == Ds402State::OP_ENABLED);
            all_axes_oe = all_axes_oe && axis_oe;

            ctrl.control_word = axis_oe ? 0x000F : ds402_enable_cw(st);

            // Desired position in rad (from stream/trajectory). If no target, hold actual.
            double q_des = motor[ax].Calculate_output_shaft_radian(sens.acutal_position_value);
            if (axis_oe && has_target && enc_targets)
                q_des = motor[ax].Calculate_output_shaft_radian(enc_targets[ax]);

            double q_cmd = q_des;
            if (axis_oe && use_shaper && has_target)
            {
                // 3rd-order discrete limiter (v/a/j) on position setpoint.
                double q = shaper_q_[ax];
                double dq = shaper_dq_[ax];
                double ddq = shaper_ddq_[ax];

                const double vmax = (cmd_vmax_[ax] > 0.0) ? cmd_vmax_[ax] : 1e9;
                const double amax = (cmd_amax_[ax] > 0.0) ? cmd_amax_[ax] : 1e9;
                const double jmax = (cmd_jmax_[ax] > 0.0) ? cmd_jmax_[ax] : 1e9;

                const double err = q_des - q;
                // target velocity from position error (one-step), then clamp.
                double dq_tgt = err / dt_safe;
                if (dq_tgt > vmax)
                    dq_tgt = vmax;
                if (dq_tgt < -vmax)
                    dq_tgt = -vmax;

                // target acceleration to reach dq_tgt, clamp.
                double ddq_tgt = (dq_tgt - dq) / dt_safe;
                if (ddq_tgt > amax)
                    ddq_tgt = amax;
                if (ddq_tgt < -amax)
                    ddq_tgt = -amax;

                // jerk-limit the acceleration change.
                const double dddq_max = jmax * dt_safe;
                double d_ddq = ddq_tgt - ddq;
                if (d_ddq > dddq_max)
                    d_ddq = dddq_max;
                if (d_ddq < -dddq_max)
                    d_ddq = -dddq_max;
                ddq += d_ddq;
                if (ddq > amax)
                    ddq = amax;
                if (ddq < -amax)
                    ddq = -amax;

                dq += ddq * dt_safe;
                if (dq > vmax)
                    dq = vmax;
                if (dq < -vmax)
                    dq = -vmax;

                const double q_next = q + dq * dt_safe;

                // Prevent tiny end-of-segment overshoot with a soft landing.
                // For larger residual error, keep the continuous S-curve update to avoid hard stop jumps.
                const bool crossed_target =
                    ((err > 0.0 && (q_des - q_next) < 0.0) || (err < 0.0 && (q_des - q_next) > 0.0));
                if (crossed_target && std::abs(err) <= 1e-3)
                {
                    q_cmd = q_des;
                    q = q_cmd;
                    dq *= 0.70;
                    ddq *= 0.60;
                    if (std::abs(err) <= 5e-4)
                    {
                        dq = 0.0;
                        ddq = 0.0;
                    }
                }
                else
                {
                    q_cmd = q_next;
                    q = q_cmd;
                }

                shaper_q_[ax] = q;
                shaper_dq_[ax] = dq;
                shaper_ddq_[ax] = ddq;
            }
            else if (use_shaper && (!axis_oe || !has_target))
            {
                // No target => hold actual and force a reset before next motion.
                shaper_reset_pending_.store(true, std::memory_order_relaxed);
            }

            const int db_raw = target_deadband_counts_.load(std::memory_order_relaxed);
            const int db = (db_raw > 0) ? db_raw : 0;

            if (axis_oe && has_target)
            {
                const int64_t enc64 = motor[ax].Calculate_Target_Encoder_Value(q_cmd);
                int32_t enc32 = clamp_i64_to_i32(enc64);

                // 首次有效：先把 last 对齐（避免第一次进入 deadband 时 last 是垃圾/陈旧值）
                if (!last_sent_target_valid_[ax])
                {
                    last_sent_target_enc_[ax] = sens.acutal_position_value; // 更安全：对齐到实际
                    last_sent_target_valid_[ax] = 1;
                }

                // Deadband：抑制 +/-1~2 count 来回抖动
                if (db > 0)
                {
                    const int32_t last = last_sent_target_enc_[ax];
                    const int32_t diff = (enc32 >= last) ? (enc32 - last) : (last - enc32);
                    if (diff <= db)
                        enc32 = last;
                }

                ctrl.target_position = enc32;
                last_sent_target_enc_[ax] = enc32;
                // valid 已经置过，这里不必重复
            }
            else
            {
                const int32_t actual = sens.acutal_position_value;
                ctrl.target_position = actual;

                // **关键补齐**：无目标时也要同步 last_sent，否则下次恢复目标会拿旧 last 做比较
                last_sent_target_enc_[ax] = actual;
                last_sent_target_valid_[ax] = 1;
            }

        }
    }

    if (all_axes_oe)
    {
        op_not_enabled_consec_.store(0, std::memory_order_relaxed);
    }
    else
    {
        uint32_t bad = op_not_enabled_consec_.load(std::memory_order_relaxed);
        if (bad < 0xFFFFFFFFu)
            ++bad;
        op_not_enabled_consec_.store(bad, std::memory_order_relaxed);
        if (bad >= kOpDisableBadCycles)
        {
            op_enabled_stable_cycles_.store(0, std::memory_order_relaxed);
            init_complete_flag_.store(false, std::memory_order_relaxed);
        }
    }
}

void EtherCATMaster::Apply_Shutdown_RT()
{
    bool all_safe = true;

    for (int si = 0; si < SLAVE_NUMBER; ++si)
    {
        for (int mi = 0; mi < MOTOR_PER_SLAVE; ++mi)
        {
            auto &ctrl = pdo_->slave[si].control[mi];
            auto &sens = pdo_->slave[si].sensor[mi];

            ctrl.target_operation_mode = kOpMode_CSP;
            ctrl.target_position = sens.acutal_position_value;

            const Ds402State st = ds402_state(sens.status_word);

            uint16_t cw = 0x0000;
            if (st == Ds402State::OP_ENABLED || st == Ds402State::SWITCHED_ON || st == Ds402State::READY_TO_SWITCH_ON)
            {
                cw = 0x0006;
                all_safe = false;
            }
            else if (st == Ds402State::SWITCH_ON_DISABLED || st == Ds402State::NOT_READY)
            {
                cw = 0x0000;
            }
            else if (st == Ds402State::FAULT || st == Ds402State::FAULT_REACTION_ACTIVE)
            {
                cw = 0x0000;
                all_safe = false;
            }
            else
            {
                cw = 0x0000;
                all_safe = false;
            }

            ctrl.control_word = cw;
        }
    }

    if (all_safe)
        ++shutdown_good_cycles_;
    else
        shutdown_good_cycles_ = 0;

    if (shutdown_good_cycles_ >= 100)
    {
        shutdown_complete_.store(true, std::memory_order_relaxed);
        shutdown_requested_.store(false, std::memory_order_relaxed);
    }
}

void EtherCATMaster::Apply_Safety_Hold_RT()
{
    if (!pdo_)
        return;

    for (int si = 0; si < SLAVE_NUMBER; ++si)
    {
        for (int mi = 0; mi < MOTOR_PER_SLAVE; ++mi)
        {
            auto &ctrl = pdo_->slave[si].control[mi];
            auto &sens = pdo_->slave[si].sensor[mi];

            ctrl.target_operation_mode = kOpMode_CSP;
            ctrl.target_position = sens.acutal_position_value;

            const Ds402State st = ds402_state(sens.status_word);
            uint16_t cw = 0x0000;
            switch (st)
            {
            case Ds402State::OP_ENABLED:
            case Ds402State::SWITCHED_ON:
            case Ds402State::READY_TO_SWITCH_ON:
            case Ds402State::QUICK_STOP_ACTIVE:
                // Force safe disabled state; no enable escalation while safety hold is active.
                cw = 0x0006;
                break;
            case Ds402State::SWITCH_ON_DISABLED:
            case Ds402State::NOT_READY:
            case Ds402State::FAULT:
            case Ds402State::FAULT_REACTION_ACTIVE:
            default:
                // Hold in place; importantly, do NOT send fault reset pulses (0x0080) here.
                cw = 0x0000;
                break;
            }
            ctrl.control_word = cw;
        }
    }

    op_enabled_stable_cycles_.store(0, std::memory_order_relaxed);
    init_complete_flag_.store(false, std::memory_order_relaxed);
}

// ========================= RT main =========================

void EtherCATMaster::Cyclic_Task()
{
    if (mlockall(MCL_CURRENT | MCL_FUTURE) != 0)
    {
        std::cerr << "[EtherCAT RT] warning: mlockall failed: "
                  << std::strerror(errno)
                  << " (consider raising memlock limit for deterministic cycle time)" << std::endl;
    }

    // 重要：以“计划时间 next_ts”作为周期基准，减少应用时间抖动传入 DC 回路
    timespec next_ts;
    clock_gettime(CLOCK_MONOTONIC, &next_ts);
    ts_add_ns(next_ts, (int64_t)CYCLE_TIME);
    uint64_t overrun_total = 0;
    int64_t max_lag_ns = 0;
    auto last_overrun_log = std::chrono::steady_clock::now();

    while (running_.load(std::memory_order_relaxed))
    {
        // 先睡到周期起点（绝对时间），醒来立刻开始收发
        const int sleep_rc = clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &next_ts, 0);
        if (sleep_rc != 0 && sleep_rc != EINTR)
        {
            std::cerr << "[EtherCAT RT] warning: clock_nanosleep failed: "
                      << std::strerror(sleep_rc) << std::endl;
        }

        timespec now_ts;
        clock_gettime(CLOCK_MONOTONIC, &now_ts);
        const int64_t lag_ns = (int64_t)ts_to_ns(now_ts) - (int64_t)ts_to_ns(next_ts);
        rt_cycle_lag_ns_.store(lag_ns, std::memory_order_relaxed);
        if (lag_ns > (int64_t)(CYCLE_TIME / 2ULL))
        {
            ++overrun_total;
            if (lag_ns > max_lag_ns)
                max_lag_ns = lag_ns;
            const auto now_wall = std::chrono::steady_clock::now();
            if (overrun_total == 1 ||
                (overrun_total % 500ULL) == 0ULL ||
                (now_wall - last_overrun_log) > std::chrono::seconds(5))
            {
                std::cerr << "[EtherCAT RT] cycle_lag_ns=" << lag_ns
                          << " max_lag_ns=" << max_lag_ns
                          << " overrun_total=" << overrun_total << std::endl;
                last_overrun_log = now_wall;
            }
        }
        rt_cycle_overrun_total_.store(overrun_total, std::memory_order_relaxed);
        rt_cycle_lag_max_ns_.store(max_lag_ns, std::memory_order_relaxed);

        // 使用计划时间作为 application_time（而不是 now_ts），降低抖动
        ecrt_master_application_time(master_, ts_to_ns(next_ts));

        ecrt_master_receive(master_);
        ecrt_domain_process(domain_);

        // states
        ecrt_master_state(master_, &master_state_);
        ecrt_domain_state(domain_, &domain_state_);
        for (int i = 0; i < SLAVE_NUMBER; ++i)
            ecrt_slave_config_state(sc_[i], &sc_state_[i]);

        Update_Pdo_Ready_Latch(domain_state_);
        Update_Shadow_Feedback();
        Update_Fault_Flag_RT();

        // 主逻辑
        if (safety_hold_.load(std::memory_order_relaxed))
        {
            Apply_Safety_Hold_RT();
        }
        else if (shutdown_requested_.load(std::memory_order_relaxed))
        {
            Apply_Shutdown_RT();
        }
        else if (!init_complete_flag_.load(std::memory_order_relaxed))
        {
            Enable_Motor_RT_CSP();
        }
        else
        {
            // 若运行中出现 fault，可退回重新使能（更安全）
            if (fault_active_.load(std::memory_order_relaxed))
            {
                init_complete_flag_.store(false, std::memory_order_relaxed);
                Enable_Motor_RT_CSP();
            }
            else
            {
                bool applied = false;

                // 1) streaming
                if (rt_stream_enabled_.load(std::memory_order_relaxed) &&
                    stream_has_target_.load(std::memory_order_acquire))
                {
                    int32_t targets[AXES];
                    uint64_t s1, s2;
                    do
                    {
                        s1 = stream_seq_.load(std::memory_order_acquire);
                        if (s1 & 1ULL)
                            continue;
                        for (int i = 0; i < AXES; ++i)
                            targets[i] = stream_target_enc_[i];
                        s2 = stream_seq_.load(std::memory_order_acquire);
                    } while (s1 != s2);

                    Apply_Targets_RT_CSP(true, targets);
                    applied = true;
                    last_stream_applied_seq_ = s2;
                }

                // 2) trajectory
                if (!applied && !move_complete_flag_.load(std::memory_order_relaxed))
                {
                    Eigen::MatrixXd local;
                    uint64_t step = 0;
                    {
                        std::lock_guard<std::mutex> lk(traj_mutex_);
                        local = traj_q_;
                        step = traj_step_;
                    }

                    if (local.size() > 0 && step < (uint64_t)local.cols())
                    {
                        int32_t targets[AXES];
                        for (int ax = 0; ax < AXES; ++ax)
                            targets[ax] = clamp_i64_to_i32(motor[ax].Calculate_Target_Encoder_Value(local(ax, (int)step)));

                        Apply_Targets_RT_CSP(true, targets);

                        {
                            std::lock_guard<std::mutex> lk(traj_mutex_);
                            ++traj_step_;
                            if (traj_step_ >= (uint64_t)traj_q_.cols())
                                move_complete_flag_.store(true, std::memory_order_relaxed);
                        }
                        applied = true;
                    }
                    else
                    {
                        move_complete_flag_.store(true, std::memory_order_relaxed);
                    }
                }

                // 3) hold
                if (!applied)
                {
                    Apply_Targets_RT_CSP(false, 0);
                }
            }
        }

        // DC sync：用计划时间 next_ts 同步参考时钟，降低抖动
        ecrt_master_sync_reference_clock_to(master_, ts_to_ns(next_ts));
        ecrt_master_sync_slave_clocks(master_);

        ecrt_domain_queue(domain_);
        ecrt_master_send(master_);

        // 下一个周期
        ts_add_ns(next_ts, (int64_t)CYCLE_TIME);
        timespec end_ts;
        clock_gettime(CLOCK_MONOTONIC, &end_ts);
        if ((int64_t)ts_to_ns(end_ts) - (int64_t)ts_to_ns(next_ts) > (int64_t)(2ULL * CYCLE_TIME))
        {
            next_ts = end_ts;
            ts_add_ns(next_ts, (int64_t)CYCLE_TIME);
        }
    }
}

// ========================= utils =========================

int32_t EtherCATMaster::clamp_i64_to_i32(int64_t v)
{
    if (v > (int64_t)INT32_MAX)
        return INT32_MAX;
    if (v < (int64_t)INT32_MIN)
        return INT32_MIN;
    return (int32_t)v;
}
void EtherCATMaster::Enable_CSP_Ack_Gating(bool en)
{
    if (en) {
        // Ack-based target gating is not wired into the RT CSP target-consumption
        // path yet. Keep this API honest to avoid a false sense of protection.
        static std::atomic<bool> warned{false};
        bool expected = false;
        if (warned.compare_exchange_strong(expected, true, std::memory_order_relaxed)) {
            std::cerr << "[EtherCAT] Enable_CSP_Ack_Gating(true) requested, "
                         "but RT ack gating is not implemented; forcing disabled."
                      << std::endl;
        }
    }
    csp_ack_gate_.store(false, std::memory_order_relaxed);
}
