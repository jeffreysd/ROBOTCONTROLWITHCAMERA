#ifndef TCP_HPP
#define TCP_HPP
#include <mutex>
#include <atomic>
#include <thread>
#include <functional>
#include <string>
#include <vector>

#include <chrono>

#include "modbus/modbus.h"

#include "tcp_modbus_config.hpp"

enum class TCPMode
{
    normal,
    modbus
};
class TCPClient
{
    private:
    TCPMode TCP_mode;

    modbus_t* ctx{nullptr};
    int sockfd{-1};// 套接字

    std::string server_ip;// 从机的ip
    int server_port;// 从机的端口
    
    std::vector<char> buffer;

    timeval response_timeout, byte_timeout;
    
    // 生命周期控制：避免析构时线程还在使用 sockfd/ctx
    std::atomic<bool> running{true};

    // 避免多线程同时触发 Reconnect（例如 watchdog + main）
    std::atomic<bool> reconnecting{false};

    // 失败计数（阈值触发重连，避免偶发抖动就频繁重连）
    std::atomic<int> io_fail_streak{0};
    std::atomic<int> watchdog_fail_streak{0};

    // 重连节流：最小间隔 + 退避
    std::mutex reconnect_mutex;
    std::chrono::steady_clock::time_point next_reconnect_allowed{std::chrono::steady_clock::time_point{}};
    std::chrono::milliseconds reconnect_backoff{200};

    static constexpr int kIoFailThreshold = 5;
    static constexpr int kWatchdogFailThreshold = 3;
    static constexpr std::chrono::milliseconds kReconnectMinInterval{200};
    static constexpr std::chrono::milliseconds kReconnectMaxBackoff{5000};

    // Modbus 读写必须串行化（libmodbus 默认非线程安全）
    std::mutex modbus_mutex;

    // normal TCP 发送/接收互斥锁
    std::mutex send_mutex, receive_mutex;

    std::thread receive_thread, modbus_watch_dog_thread;// 线程管理

    void Receive_Data(void);// 接收数据
    void Process_Data(void);// 根据规定的协议处理数据

    void ModBus_Watch_Dog(void);

    // 返回 true 表示已成功恢复连接
    bool Reconnect(void);

    // 触发重连（带阈值/节流/退避）；在多线程环境下安全
    void Trigger_Reconnect(const char* reason, int err);

    // 根据 errno 判断是否需要重连（连接已断/超时等）
    static bool Need_Reconnect(int err);

    // 这些错误建议立即重连（无需等待达到阈值）
    static bool Severe_Err(int err);

    // 重连成功后做一次 PLC 侧状态兜底（例如清零完成信号）
    void On_Reconnected_Under_Lock();

    public:
    PLCState PLC_state;
    RobotBitStateDir robot_bit_state_dir;
    RobotIntStateDir robot_int_state_dir;

    /**
     * @brief 构造函数
     * @param server_ip_ 从机IP地址
     * @param port_ 从机端口号
     */
    TCPClient(TCPMode TCP_mode_, const std::string& server_ip_, int server_port_, timeval response_timeout_, timeval byte_timeout_, size_t buffer_size_);
    TCPClient(TCPMode TCP_mode_, const std::string& server_ip_, int server_port_, size_t buffer_size_);
    TCPClient(TCPMode TCP_mode_, const std::string& server_ip_, int server_port_, timeval response_timeout_, timeval byte_timeout_);
    
    ~TCPClient();

    /**
     * @brief 发送数据
     * @param data_ 命令字符串
     * @return true 发送成功
     * @return false 发送失败
     */
    bool Send_Data(const std::string data_);

    /**
    * @brief 0x01：读线圈状态: 00 01 00 00 00 06 01        01 67 89 00 05 
    *          Modbus 功能码：0x01（读线圈状态）作用：从 Modbus 从机设备读取一组线圈（Coils）的开关状态（ON/OFF）。
    * @param addr_ 要读取的第一个线圈的地址
    * @param nb_ 读取数量
    * @param dest_ 数据存储缓冲区
    * @return int 成功读取的线圈数量（与 nb 相同）失败返回-1，可通过 errno 获取错误原因：
                • EINVAL：参数无效（如 addr 或 nb 超范围）
                • ECONNRESET：连接中断
                • ETIMEDOUT：响应超时
    */
    int Read_Coil_Status(int addr_, int nb_, uint8_t *dest_);
    int Read_Register_Status(int addr_, int nb_, uint16_t *dest_);
    /**
     * @brief 写单个线圈
     * @param coil_addr 线圈地址
     * @param status 状态 0：off 1：on 其它非零值也是1。
     * @return int 
     *                  - 成功：返回1（固定值，表示写入1个线圈）
     *                  - 失败：返回-1，错误原因可通过errno获取：
    */
    int Write_Single_Coil(int coil_addr_, int status_);
    
    /**
     * @brief 写单个保持寄存器 0x06
     * @param reg_addr 地址
     * @param value 值
     * @return int 成功返回1失败返回-1
     */
    int Write_Single_Register(int reg_addr_, const uint16_t value_);
};
#endif