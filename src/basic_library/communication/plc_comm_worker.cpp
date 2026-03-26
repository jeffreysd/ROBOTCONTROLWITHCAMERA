#include "plc_comm_worker.hpp"

#include <cerrno>
#include <cstring>
#include <sstream>
#include <vector>
#include <algorithm>

#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/socket.h>

#include "debug.hpp"

namespace {

static void set_tcp_nodelay_keepalive(modbus_t* ctx) {
    if (!ctx) return;
    int fd = modbus_get_socket(ctx);
    if (fd < 0) return;

    int one = 1;
    (void)setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
    (void)setsockopt(fd, SOL_SOCKET, SO_KEEPALIVE, &one, sizeof(one));

#ifdef TCP_KEEPIDLE
    int idle = 10;
    (void)setsockopt(fd, IPPROTO_TCP, TCP_KEEPIDLE, &idle, sizeof(idle));
#endif
#ifdef TCP_KEEPINTVL
    int intvl = 3;
    (void)setsockopt(fd, IPPROTO_TCP, TCP_KEEPINTVL, &intvl, sizeof(intvl));
#endif
#ifdef TCP_KEEPCNT
    int cnt = 3;
    (void)setsockopt(fd, IPPROTO_TCP, TCP_KEEPCNT, &cnt, sizeof(cnt));
#endif
}

static std::string err_str(int err) {
    std::ostringstream oss;
    oss << err << ":" << std::strerror(err);
    return oss.str();
}

} // namespace

PLCCommWorker::PLCCommWorker(const Config& cfg)
    : cfg_(cfg)
{
    backoff_ = cfg_.backoff_min;
    mode_.store(0, std::memory_order_release);
    candidate_mode_ = 0;
    stable_count_ = 0;
    last_ok_ = std::chrono::steady_clock::now();
    next_watchdog_ = std::chrono::steady_clock::now();
}

PLCCommWorker::~PLCCommWorker() {
    Stop();
}

void PLCCommWorker::Start() {
    if (th_.joinable()) return;
    stop_.store(false, std::memory_order_release);
    th_ = std::thread(&PLCCommWorker::ThreadMain, this);
}

void PLCCommWorker::Stop() {
    stop_.store(true, std::memory_order_release);
    if (th_.joinable()) {
        th_.join();
    }
    Disconnect();
}

bool PLCCommWorker::WriteRegisterAsync(uint16_t reg_addr, uint16_t value) {
    // 关键寄存器走无锁 mailbox：完全不触碰 mutex（避免与主/实时线程竞争）
    if (cfg_.enable_fast_mailbox && reg_addr == cfg_.fast_mailbox_reg_addr) {
        const uint64_t packed = (1ull << 63) | static_cast<uint64_t>(value);
        fast_mailbox_.store(packed, std::memory_order_release);
        return true;
    }

    // 对调用者非阻塞：拿不到锁就丢弃
    if (!q_mu_.try_lock()) {
        writes_dropped_.fetch_add(1, std::memory_order_relaxed);
        return false;
    }
    std::unique_lock<std::mutex> lk(q_mu_, std::adopt_lock);

    // last-write-wins
    auto it = pending_.find(reg_addr);
    if (it == pending_.end()) {
        if (pending_.size() >= cfg_.max_pending_writes) {
            lk.unlock();
            writes_dropped_.fetch_add(1, std::memory_order_relaxed);
            pending_writes_.store(pending_.size(), std::memory_order_relaxed);
            return false;
        }
        pending_.emplace(reg_addr, value);
    } else {
        it->second = value;
    }

    lk.unlock();
    pending_writes_.store(pending_.size(), std::memory_order_relaxed);
    return true;
}

PLCCommWorker::Stats PLCCommWorker::GetStats() const {
    Stats s;
    s.read_ok = read_ok_.load(std::memory_order_relaxed);
    s.read_fail = read_fail_.load(std::memory_order_relaxed);
    s.write_ok = write_ok_.load(std::memory_order_relaxed);
    s.write_fail = write_fail_.load(std::memory_order_relaxed);
    s.writes_dropped = writes_dropped_.load(std::memory_order_relaxed);
    s.reconnects = reconnects_.load(std::memory_order_relaxed);
    s.consecutive_fail = consecutive_fail_.load(std::memory_order_relaxed);
    s.pending_writes = pending_writes_.load(std::memory_order_relaxed);
    s.last_errno = last_errno_.load(std::memory_order_relaxed);
    return s;
}

void PLCCommWorker::ThreadMain() {
    auto next = std::chrono::steady_clock::now();

    while (!stop_.load(std::memory_order_acquire)) {
        // 连接与退避
        (void)EnsureConnected();

        // 健康度：超过 stale_timeout 且近期无成功 IO -> invalid
        auto now = std::chrono::steady_clock::now();
        if (now - last_ok_ > cfg_.stale_timeout) {
            mode_.store(cfg_.mode_invalid, std::memory_order_release);
        }

        if (ctx_) {
            // watchdog（写线圈）
            if (cfg_.enable_watchdog && now >= next_watchdog_) {
                (void)DoWatchdog();
                next_watchdog_ = now + cfg_.watchdog_period;
            }

            // 写队列（不占用队列锁做 IO）
            DrainWrites();

            // 周期读
            (void)DoReadMode();
        }

        next += cfg_.cycle;
        auto now2 = std::chrono::steady_clock::now();
        if (now2 > next + cfg_.cycle * 2) {
            next = now2;
        }
        std::this_thread::sleep_until(next);
    }
}

bool PLCCommWorker::EnsureConnected() {
    auto now = std::chrono::steady_clock::now();
    if (ctx_) return true;

    if (next_reconnect_ != std::chrono::steady_clock::time_point{} && now < next_reconnect_) {
        return false;
    }

    // create ctx
    ctx_ = modbus_new_tcp(cfg_.server_ip.c_str(), cfg_.server_port);
    if (!ctx_) {
        MarkIoFail(errno);
        next_reconnect_ = now + backoff_;
        backoff_ = std::min(cfg_.backoff_max, backoff_ * 2);
        return false;
    }

    // unit id
    (void)modbus_set_slave(ctx_, cfg_.unit_id);

    // error recovery
    modbus_set_error_recovery(ctx_, (modbus_error_recovery_mode)(MODBUS_ERROR_RECOVERY_LINK | MODBUS_ERROR_RECOVERY_PROTOCOL));

    // timeouts
    modbus_set_response_timeout(ctx_, cfg_.response_timeout.tv_sec, cfg_.response_timeout.tv_usec);
    modbus_set_byte_timeout(ctx_, cfg_.byte_timeout.tv_sec, cfg_.byte_timeout.tv_usec);

    if (modbus_connect(ctx_) == -1) {
        int err = errno;
        OutPut_Error_Log(std::string("PLCCommWorker: modbus_connect failed: ") + modbus_strerror(err));
        modbus_free(ctx_);
        ctx_ = nullptr;
        MarkIoFail(err);
        next_reconnect_ = now + backoff_;
        backoff_ = std::min(cfg_.backoff_max, backoff_ * 2);
        return false;
    }

    set_tcp_nodelay_keepalive(ctx_);

    // connected
    reconnects_.fetch_add(1, std::memory_order_relaxed);
    backoff_ = cfg_.backoff_min;
    next_reconnect_ = std::chrono::steady_clock::time_point{};

    // 连接成功就刷新 last_ok，避免刚连上就被 stale 判 invalid
    last_ok_ = std::chrono::steady_clock::now();
    return true;
}

void PLCCommWorker::Disconnect() {
    if (!ctx_) return;
    modbus_close(ctx_);
    modbus_free(ctx_);
    ctx_ = nullptr;
}

bool PLCCommWorker::DoWatchdog() {
    if (!ctx_) return false;
    int ret = modbus_write_bit(ctx_, cfg_.watchdog_coil_addr, cfg_.watchdog_value);
    if (ret == -1) {
        MarkIoFail(errno);
        return false;
    }
    MarkIoOk();
    return true;
}

void PLCCommWorker::DrainWrites() {
    if (!ctx_) return;

    // 1) 先处理 fast mailbox（无锁 last-write-wins）
    if (cfg_.enable_fast_mailbox) {
        const uint64_t packed = fast_mailbox_.exchange(0, std::memory_order_acq_rel);
        if (packed & (1ull << 63)) {
            const uint16_t value = static_cast<uint16_t>(packed & 0xFFFFull);
            int ret = modbus_write_register(ctx_, cfg_.fast_mailbox_reg_addr, value);
            if (ret == -1) {
                int err = errno;
                write_fail_.fetch_add(1, std::memory_order_relaxed);
                last_errno_.store(err, std::memory_order_relaxed);
                MarkIoFail(err);
                if (cfg_.drop_writes_when_unhealthy) {
                    writes_dropped_.fetch_add(1, std::memory_order_relaxed);
                } else {
                    // best-effort: 回填 mailbox（覆盖即可）
                    const uint64_t repack = (1ull << 63) | static_cast<uint64_t>(value);
                    fast_mailbox_.store(repack, std::memory_order_release);
                }
                // 写失败后直接返回（让重连逻辑接管）
                return;
            }
            write_ok_.fetch_add(1, std::memory_order_relaxed);
            MarkIoOk();
        }
    }

    std::unordered_map<uint16_t, uint16_t> local;
    {
        std::lock_guard<std::mutex> lk(q_mu_);
        if (pending_.empty()) return;
        local.swap(pending_);
    }
    pending_writes_.store(0, std::memory_order_relaxed);

    int written = 0;
    for (auto it = local.begin(); it != local.end(); ++it) {
        if (written >= cfg_.max_writes_per_cycle) {
            // 超出本周期上限的，放回 pending（best-effort，不阻塞调用者）
            if (q_mu_.try_lock()) {
                std::unique_lock<std::mutex> lk(q_mu_, std::adopt_lock);
                for (auto it2 = it; it2 != local.end(); ++it2) {
                    pending_[it2->first] = it2->second;
                }
                lk.unlock();
                pending_writes_.store(pending_.size(), std::memory_order_relaxed);
            } else {
                // 计算剩余数量并计入丢弃（避免阻塞调用者）
                size_t remain = 0;
                for (auto it2 = it; it2 != local.end(); ++it2) remain++;
                writes_dropped_.fetch_add(remain, std::memory_order_relaxed);
            }
            break;
        }

        const auto& kv = *it;
        int ret = modbus_write_register(ctx_, kv.first, kv.second);
        if (ret == -1) {
            int err = errno;
            write_fail_.fetch_add(1, std::memory_order_relaxed);
            last_errno_.store(err, std::memory_order_relaxed);
            MarkIoFail(err);

            // 不健康时按策略丢写
            if (cfg_.drop_writes_when_unhealthy) {
                // 失败后直接放弃当前及剩余写请求（fail-safe）
                size_t remain = 0;
                for (auto it2 = it; it2 != local.end(); ++it2) remain++;
                writes_dropped_.fetch_add(remain, std::memory_order_relaxed);
            } else {
                // 回填未写部分（best-effort）
                if (q_mu_.try_lock()) {
                    std::unique_lock<std::mutex> lk(q_mu_, std::adopt_lock);
                    pending_[kv.first] = kv.second;
                    lk.unlock();
                }
            }
            return;
        }

        write_ok_.fetch_add(1, std::memory_order_relaxed);
        MarkIoOk();
        written++;
    }
}

bool PLCCommWorker::DoReadMode() {
    if (!ctx_) return false;

    // 注意：modbus_read_registers 需要足够大的缓冲区
    std::vector<uint16_t> buf;
    buf.resize(static_cast<size_t>(std::max(1, cfg_.read_reg_nb)));
    int ret = modbus_read_registers(ctx_, cfg_.read_reg_addr, cfg_.read_reg_nb, buf.data());
    if (ret == -1) {
        int err = errno;
        read_fail_.fetch_add(1, std::memory_order_relaxed);
        last_errno_.store(err, std::memory_order_relaxed);
        MarkIoFail(err);
        return false;
    }

    read_ok_.fetch_add(1, std::memory_order_relaxed);
    MarkIoOk();

    int m = static_cast<int>(buf[0]);
    if (cfg_.mode_stable_required <= 1) {
        mode_.store(m, std::memory_order_release);
        candidate_mode_ = m;
        stable_count_ = 1;
        return true;
    }

    if (m == candidate_mode_) {
        stable_count_++;
    } else {
        candidate_mode_ = m;
        stable_count_ = 1;
    }

    if (stable_count_ >= cfg_.mode_stable_required) {
        mode_.store(candidate_mode_, std::memory_order_release);
    }
    return true;
}

void PLCCommWorker::MarkIoOk() {
    last_ok_ = std::chrono::steady_clock::now();
    consecutive_fail_.store(0, std::memory_order_relaxed);
}

void PLCCommWorker::MarkIoFail(int err) {
    auto now = std::chrono::steady_clock::now();
    last_errno_.store(err, std::memory_order_relaxed);
    int fails = consecutive_fail_.fetch_add(1, std::memory_order_relaxed) + 1;

    // 达到阈值则断开并进入退避重连
    if (fails >= cfg_.reconnect_fail_threshold) {
        Disconnect();
        next_reconnect_ = now + backoff_;
        backoff_ = std::min(cfg_.backoff_max, backoff_ * 2);

        // fail-safe: 标记失联
        mode_.store(cfg_.mode_invalid, std::memory_order_release);

        // 不健康时丢写（清空）
        if (cfg_.drop_writes_when_unhealthy) {
            if (q_mu_.try_lock()) {
                std::unique_lock<std::mutex> lk(q_mu_, std::adopt_lock);
                size_t dropped = pending_.size();
                pending_.clear();
                lk.unlock();
                writes_dropped_.fetch_add(dropped, std::memory_order_relaxed);
                pending_writes_.store(0, std::memory_order_relaxed);
            }
        }
    }
}
