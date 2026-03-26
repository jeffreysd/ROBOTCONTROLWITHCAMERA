#pragma once

#include <atomic>
#include <chrono>
#include <cstdint>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>

#include <sys/time.h>
#include "modbus/modbus.h"

// 工业级：PLC 通讯完全独占（单线程 IO + 非阻塞投递写）
//
// 设计原则：
// - 主线程/控制线程绝不触碰 libmodbus，避免锁竞争/优先级反转
// - WriteRegisterAsync() 对调用者 100% 非阻塞（try_lock，失败即丢弃并计数）
// - 读到的是对齐的临时缓冲，再写入 atomic，不写 packed 结构体内存
// - 自动重连（退避），失联时 Mode() 返回 mode_invalid
class PLCCommWorker {
public:
    struct Config {
        std::string server_ip = "127.0.0.1";
        int server_port = 502;
        int unit_id = 1;

        int read_reg_addr = 1510; // D1510 (0-based holding registers)
        int read_reg_nb = 1;

        std::chrono::milliseconds cycle{32};
        std::chrono::milliseconds watchdog_period{100};
        bool enable_watchdog = true;
        int watchdog_coil_addr = 1000; // M1000
        int watchdog_value = 1;

        // 超时必须完整初始化（tv_sec + tv_usec）
        timeval response_timeout{1, 0};    // 1s
        timeval byte_timeout{0, 200000};   // 200ms

        // 健康度
        int mode_invalid = -1;
        int mode_stable_required = 1; // 1 = 不防抖（可捕捉短脉冲）
        std::chrono::milliseconds stale_timeout{2000};

        // 写入策略
        bool drop_writes_when_unhealthy = true;
        // 为关键寄存器启用无锁 mailbox（last-write-wins，调用者 0 锁竞争）
        // 典型用途：把 D1510 这类“命令/握手寄存器”的写完全从锁里移除。
        bool enable_fast_mailbox = true;
        uint16_t fast_mailbox_reg_addr = 1510;
        size_t max_pending_writes = 128;       // last-write-wins map size
        int max_writes_per_cycle = 16;

        // 重连退避
        std::chrono::milliseconds backoff_min{200};
        std::chrono::milliseconds backoff_max{5000};
        int reconnect_fail_threshold = 2; // 连续失败几次后断开并进入退避重连
    };

    struct Stats {
        uint64_t read_ok = 0;
        uint64_t read_fail = 0;
        uint64_t write_ok = 0;
        uint64_t write_fail = 0;
        uint64_t writes_dropped = 0;
        uint64_t reconnects = 0;
        int consecutive_fail = 0;
        size_t pending_writes = 0;
        int last_errno = 0;
    };

    explicit PLCCommWorker(const Config& cfg);
    ~PLCCommWorker();

    void Start();
    void Stop();

    // 主线程读取：无锁
    int Mode() const { return mode_.load(std::memory_order_acquire); }

    // 主线程投递写：绝不阻塞；返回 false 表示未被接受（锁竞争或队列满）
    bool WriteRegisterAsync(uint16_t reg_addr, uint16_t value);

    // 可选：读取健康统计（会加锁，但不建议在实时线程高频调用）
    Stats GetStats() const;

private:
    void ThreadMain();

    bool EnsureConnected();
    void Disconnect();

    bool DoWatchdog();
    bool DoReadMode();
    void DrainWrites();

    void MarkIoOk();
    void MarkIoFail(int err);

private:
    Config cfg_;

    std::atomic<bool> stop_{false};
    std::thread th_;

    std::atomic<int> mode_{0};

    // 防抖状态
    int candidate_mode_ = 0;
    int stable_count_ = 0;

    // libmodbus context（只在 worker 线程使用）
    modbus_t* ctx_{nullptr};

    // 无锁 mailbox（last-write-wins）。
    // 0 表示空；最高位表示 pending（避免 value=0 与空冲突）。
    // Producer（任意线程）：store(pending|value)；Consumer（worker）：exchange(0)
    std::atomic<uint64_t> fast_mailbox_{0};

    // 写队列：last-write-wins（只有 worker 线程会 lock_guard；调用者只 try_lock，避免阻塞）
    mutable std::mutex q_mu_;
    std::unordered_map<uint16_t, uint16_t> pending_;

    // 统计（全部用原子，避免 WriteRegisterAsync() 为了记账去抢锁 -> 反而阻塞实时线程）
    std::atomic<uint64_t> read_ok_{0};
    std::atomic<uint64_t> read_fail_{0};
    std::atomic<uint64_t> write_ok_{0};
    std::atomic<uint64_t> write_fail_{0};
    std::atomic<uint64_t> writes_dropped_{0};
    std::atomic<uint64_t> reconnects_{0};
    std::atomic<int> consecutive_fail_{0};
    std::atomic<size_t> pending_writes_{0};
    std::atomic<int> last_errno_{0};

    // 连接/退避
    std::chrono::steady_clock::time_point last_ok_{std::chrono::steady_clock::now()};
    std::chrono::steady_clock::time_point next_reconnect_{std::chrono::steady_clock::time_point{}};
    std::chrono::milliseconds backoff_{200};

    // watchdog 定时
    std::chrono::steady_clock::time_point next_watchdog_{std::chrono::steady_clock::now()};
};
