#include <cstring>
#include <iostream>
#include <sstream>
#include <unistd.h>
#include <sys/socket.h>
#include <arpa/inet.h>
#include <system_error>
#include <cerrno>

#include <algorithm>

#include "tcp.hpp"
#include "debug.hpp"

TCPClient::TCPClient(TCPMode TCP_mode_, const std::string& server_ip_, int server_port_, timeval response_timeout_, timeval byte_timeout_, size_t buffer_size_)
 : TCP_mode(TCP_mode_), server_ip(server_ip_), server_port(server_port_), response_timeout(response_timeout_), byte_timeout(byte_timeout_)
{
    switch (TCP_mode)
    {
        case TCPMode::normal:
        {
            buffer.resize(buffer_size_);
            // 设置服务器地址
            struct sockaddr_in server_addr;
            memset(&server_addr, 0, sizeof(server_addr));
            server_addr.sin_family = AF_INET;
            server_addr.sin_port = htons(server_port);
            if (inet_pton(AF_INET, server_ip.c_str(), &server_addr.sin_addr) <= 0)
            {
                OutPut_Error_Log("TCPClient: Invalid address/Address not supported.");
                return;
            }
            
            // 创建套接字
            sockfd = socket(AF_INET, SOCK_STREAM, 0);
            if (sockfd < 0)
            {
                OutPut_Error_Log("TCPClient: Error creating socket.");
                return;
            }
            else if (connect(sockfd, (struct sockaddr*)&server_addr, sizeof(server_addr)) < 0)// 连接到服务器
            {
                OutPut_Error_Log("TCPClient: Connection failed.");
                close(sockfd);
                return;
            }
            else
            {
                receive_thread = std::thread(&TCPClient::Receive_Data, this);
            }
            break;
        }
        case TCPMode::modbus:
        {
            // 1. 创建 TCP 上下文
            ctx = modbus_new_tcp(server_ip.c_str(), server_port);
            if (!ctx)
            {
                OutPut_Error_Log((std::ostringstream() << "TCPClient: Failed to create context: " << modbus_strerror(errno)).str());
                return;
            }

            // 2. 配置超时（单位：秒+微秒）
            modbus_set_response_timeout(ctx, response_timeout.tv_sec, response_timeout.tv_usec);
            modbus_set_byte_timeout(ctx, byte_timeout.tv_sec, byte_timeout.tv_usec);

            // 3. 建立连接
            if (modbus_connect(ctx) == -1)
            {
                OutPut_Error_Log((std::ostringstream() << "TCPClient: Connection failed: " << modbus_strerror(errno)).str());
                modbus_free(ctx);
                ctx = nullptr;
                return;
            }
            else
            {
                // 初次连接成功：做一次 PLC 侧状态兜底（清零完成信号/拉起 watchdog）
                {
                    std::lock_guard<std::mutex> lk(modbus_mutex);
                    On_Reconnected_Under_Lock();
                }
                modbus_watch_dog_thread = std::thread(&TCPClient::ModBus_Watch_Dog, this);
            }
            break;
        }
    }
}
TCPClient::TCPClient(TCPMode TCP_mode_, const std::string& server_ip_, int server_port_, size_t buffer_size_) : TCPClient(TCP_mode_, server_ip_, server_port_, timeval (), timeval (), buffer_size_){}
TCPClient::TCPClient(TCPMode TCP_mode_, const std::string& server_ip_, int server_port_, timeval response_timeout_, timeval byte_timeout_) : TCPClient(TCP_mode_, server_ip_, server_port_, response_timeout_, byte_timeout_, 0){}
TCPClient::~TCPClient()
{
    // 通知线程退出
    running.store(false);

    switch (TCP_mode)
    {
        case TCPMode::normal:
        {
            // 先 shutdown 以打断阻塞 recv
            if (sockfd >= 0)
            {
                ::shutdown(sockfd, SHUT_RDWR);
                ::close(sockfd);
                sockfd = -1;
            }

            if (receive_thread.joinable())
                receive_thread.join();
            break;
        }
        case TCPMode::modbus:
        {
            if (modbus_watch_dog_thread.joinable())
                modbus_watch_dog_thread.join();

            std::lock_guard<std::mutex> lk(modbus_mutex);
            if (ctx)
            {
                modbus_close(ctx);
                modbus_free(ctx);
                ctx = nullptr;
            }
            break;
        }
    }
}

bool TCPClient::Send_Data(const std::string data_)
{
    std::lock_guard<std::mutex> lock(send_mutex);

    if (TCP_mode != TCPMode::normal)
    {
        OutPut_Error_Log("TCPClient: Send_Data called in non-normal mode.");
        return false;
    }

    if (sockfd < 0)
        return false;

    // 添加长度头 (网络字节序)
    uint32_t length = htonl(data_.size());
    
    // 先发送长度头
    if (send(sockfd, &length, sizeof(length), 0) < 0)
    {
        OutPut_Error_Log("TCPClient: Error sending data length, connection to server lost.");
        ::shutdown(sockfd, SHUT_RDWR);
        ::close(sockfd);
        sockfd = -1;
        return false;
    }
    
    // 发送实际命令数据
    if (send(sockfd, data_.c_str(), data_.size(), 0) < 0)
    {
        OutPut_Error_Log("TCPClient: Error sending data, connection to server lost.");
        ::shutdown(sockfd, SHUT_RDWR);
        ::close(sockfd);
        sockfd = -1;
        return false;
    }

    return true;
}

bool TCPClient::Reconnect(void)
{
    switch (TCP_mode)
    {
        case TCPMode::normal:
        {
            if (!running.load()) return false;

            // 关闭现有连接
            if (sockfd >= 0)
            {
                ::shutdown(sockfd, SHUT_RDWR);
                ::close(sockfd);
                sockfd = -1;
            }

            // 设置服务器地址
            struct sockaddr_in server_addr;
            memset(&server_addr, 0, sizeof(server_addr));
            server_addr.sin_family = AF_INET;
            server_addr.sin_port = htons(server_port);
            if (inet_pton(AF_INET, server_ip.c_str(), &server_addr.sin_addr) <= 0)
            {
                OutPut_Error_Log("Invalid address during reconnect.");
                return false;
            }
            
            // 创建套接字
            sockfd = socket(AF_INET, SOCK_STREAM, 0);
            if (sockfd < 0)
            {
                OutPut_Error_Log("TCPClient: Error creating socket for reconnect.");
                return false;
            }
            else if (connect(sockfd, (struct sockaddr*)&server_addr, sizeof(server_addr)) < 0)
            {
                OutPut_Error_Log("TCPClient: Reconnect attempt failed.");
                close(sockfd);
                sockfd = -1;
                return false;
            }
            return sockfd >= 0;
        }
        case TCPMode::modbus:
        {
            if (!running.load()) return false;

            // 重新建立 modbus 连接：先释放旧 ctx
            {
                std::lock_guard<std::mutex> lk(modbus_mutex);
                if (ctx)
                {
                    modbus_close(ctx);
                    modbus_free(ctx);
                    ctx = nullptr;
                }

                // 1. 创建 TCP 上下文
                ctx = modbus_new_tcp(server_ip.c_str(), server_port);
                if (!ctx)
                {
                    OutPut_Error_Log((std::ostringstream() << "TCPClient: Failed to create context: " << modbus_strerror(errno)).str());
                    return false;
                }

                // 2. 配置超时（单位：秒+微秒）
                modbus_set_response_timeout(ctx, response_timeout.tv_sec, response_timeout.tv_usec);
                modbus_set_byte_timeout(ctx, byte_timeout.tv_sec, byte_timeout.tv_usec);

                // 3. 建立连接
                if (modbus_connect(ctx) == -1)
                {
                    OutPut_Error_Log((std::ostringstream() << "TCPClient: Connection failed: " << modbus_strerror(errno)).str());
                    modbus_free(ctx);
                    ctx = nullptr;
                    return false;
                }

                // 重连成功后：兜底清零完成信号 & 拉起 watchdog
                On_Reconnected_Under_Lock();
            }
            io_fail_streak.store(0);
            watchdog_fail_streak.store(0);
            return true;
        }
    }

    return false;
}
void TCPClient::Receive_Data(void)
{
    while (running.load())
    {
        if (sockfd < 0)
        {
            std::this_thread::sleep_for(std::chrono::milliseconds(200));
            continue;
        }

        // 这个读取是阻塞读取，会一直卡在这里直到读到数据。
        ssize_t n = recv(sockfd, buffer.data(), buffer.size(), 0);
        if (n <= 0)
        {
            if (!running.load()) break;
            if (sockfd >= 0)
            {
                ::shutdown(sockfd, SHUT_RDWR);
                ::close(sockfd);
                sockfd = -1;
            }
            OutPut_Error_Log("TCPClient: Connection to server lost");
            Reconnect();
        }
        else
            Process_Data();
    }
}
void TCPClient::Process_Data(void)
{

}
void TCPClient::ModBus_Watch_Dog()
{
    auto last_log = std::chrono::steady_clock::now() - std::chrono::seconds(10);
    while (running.load())
    {
        int ret = Write_Single_Coil(1000, 1); // 0-based: M1000 -> 1000
        if (ret == -1)
        {
            int err = errno;

            int streak = watchdog_fail_streak.fetch_add(1) + 1;

            // 限频打印（避免 100ms 一条刷屏）
            auto now = std::chrono::steady_clock::now();
            if (now - last_log > std::chrono::seconds(2))
            {
                last_log = now;
                OutPut_Error_Log((std::ostringstream ()
                    << "TCPClient: Watchdog write failed (streak=" << streak << "): "
                    << modbus_strerror(err)).str());
            }

            if (Need_Reconnect(err) && (Severe_Err(err) || streak >= kWatchdogFailThreshold))
            {
                Trigger_Reconnect("watchdog", err);
                watchdog_fail_streak.store(0);
            }
        }
        else
        {
            watchdog_fail_streak.store(0);
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
}

bool TCPClient::Need_Reconnect(int err)
{
    switch (err)
    {
        case ECONNRESET:
        case ETIMEDOUT:
        case EPIPE:
        case ENOTCONN:
        case EBADF:
        case ECONNABORTED:
        case EHOSTUNREACH:
        case ENETUNREACH:
            return true;
        default:
            return false;
    }
}

bool TCPClient::Severe_Err(int err)
{
    // 这类错误往往意味着 fd/连接已经不可用：直接重连，不必等到阈值
    switch (err)
    {
        case EBADF:
        case ENOTCONN:
        case ECONNRESET:
        case EPIPE:
        case ECONNABORTED:
            return true;
        default:
            return false;
    }
}

void TCPClient::Trigger_Reconnect(const char* reason, int err)
{
    if (!running.load()) return;

    bool expected = false;
    if (!reconnecting.compare_exchange_strong(expected, true))
        return; // 其他线程已在重连

    // 节流 + 退避：避免网络抖动时疯狂重连
    auto now = std::chrono::steady_clock::now();
    {
        std::lock_guard<std::mutex> lk(reconnect_mutex);
        if (now < next_reconnect_allowed)
        {
            reconnecting.store(false);
            return;
        }
        next_reconnect_allowed = now + std::max(kReconnectMinInterval, reconnect_backoff);
    }

    OutPut_Error_Log((std::ostringstream() << "TCPClient: Trigger reconnect (" << reason
        << "), err=" << err << ": " << modbus_strerror(err)).str());

    bool ok = Reconnect();

    // 成功则退避归零；失败则指数退避（上限封顶）
    if (ok)
    {
        reconnect_backoff = kReconnectMinInterval;
        io_fail_streak.store(0);
        watchdog_fail_streak.store(0);
    }
    else
    {
        reconnect_backoff = std::min(kReconnectMaxBackoff, reconnect_backoff * 2);
    }

    reconnecting.store(false);
}

void TCPClient::On_Reconnected_Under_Lock()
{
    if (!ctx) return;

    // 1) 拉起 watchdog 位（M1000）
    (void)modbus_write_bit(ctx, 1000, 1);

    // 2) 清零“完成”信号，避免断线重连后 PLC 误认为动作已完成
    //    你工程里至少会用到 1121；这里顺手把 1121~1138 一并清零（连续完成位）
    const int start = 1121;
    const int count = 18; // 1121..1138
    std::vector<uint8_t> zeros((size_t)count, 0);
    (void)modbus_write_bits(ctx, start, count, zeros.data());
}
int TCPClient::Read_Coil_Status(int addr_, int nb_, uint8_t *dest_)
{
    int ret = -1;
    int err = 0;
    {
        std::lock_guard<std::mutex> lk(modbus_mutex);
        if (!ctx) return -1;
        ret = modbus_read_bits(ctx, addr_, nb_, dest_);
        if (ret == -1) err = errno;
    }
    if (ret == -1)
    {
        OutPut_Error_Log((std::ostringstream () << "TCPClient: From: " << addr_ << " read " << nb_ << " states failed, because: " << modbus_strerror(err)).str());
        if (Need_Reconnect(err))
        {
            int streak = io_fail_streak.fetch_add(1) + 1;
            if (Severe_Err(err) || streak >= kIoFailThreshold)
            {
                Trigger_Reconnect("read_bits", err);
                io_fail_streak.store(0);
            }
        }
    }
    else
    {
        io_fail_streak.store(0);
    }
    return ret;
}
int TCPClient::Read_Register_Status(int addr_, int nb_, uint16_t *dest_)
{
    int ret = -1;
    int err = 0;
    {
        std::lock_guard<std::mutex> lk(modbus_mutex);
        if (!ctx) return -1;
        ret = modbus_read_registers(ctx, addr_, nb_, dest_);
        if (ret == -1) err = errno;
    }
    if (ret == -1)
    {
        OutPut_Error_Log((std::ostringstream () << "TCPClient: From: " << addr_ << " read " << nb_ << " states failed, because: " << modbus_strerror(err)).str());
        if (Need_Reconnect(err))
        {
            int streak = io_fail_streak.fetch_add(1) + 1;
            if (Severe_Err(err) || streak >= kIoFailThreshold)
            {
                Trigger_Reconnect("read_registers", err);
                io_fail_streak.store(0);
            }
        }
    }
    else
    {
        io_fail_streak.store(0);
    }
    return ret;
}
//0x02：读离散量输入: 00 01 00 00 00 06 01      02 67 89 00 05 
int TCPClient::Write_Single_Coil(int coil_addr_, int status_)
{
    int ret = -1;
    int err = 0;
    {
        std::lock_guard<std::mutex> lk(modbus_mutex);
        if (!ctx) return -1;
        ret = modbus_write_bit(ctx, coil_addr_, status_);
        if (ret == -1) err = errno;
    }
    if (ret == -1)
    {
        OutPut_Error_Log("TCPClient: Failed to set single coil: " + std::to_string(coil_addr_) + ", because: " + std::string(modbus_strerror(err)));
        if (Need_Reconnect(err))
        {
            int streak = io_fail_streak.fetch_add(1) + 1;
            if (Severe_Err(err) || streak >= kIoFailThreshold)
            {
                Trigger_Reconnect("write_bit", err);
                io_fail_streak.store(0);
            }
        }
    }
    else
    {
        io_fail_streak.store(0);
    }
    return ret;  //成功时，返回1；失败时，返回-1。
}
int TCPClient::Write_Single_Register(int reg_addr_, const uint16_t value_)
{
    int ret = -1;
    int err = 0;
    {
        std::lock_guard<std::mutex> lk(modbus_mutex);
        if (!ctx) return -1;
        ret = modbus_write_register(ctx, reg_addr_, value_);
        if (ret == -1) err = errno;
    }
    if (ret == -1)
    {
        OutPut_Error_Log("TCPClient: Failed to set single register: " + std::to_string(reg_addr_) + ", because: " + std::string(modbus_strerror(err)));
        if (Need_Reconnect(err))
        {
            int streak = io_fail_streak.fetch_add(1) + 1;
            if (Severe_Err(err) || streak >= kIoFailThreshold)
            {
                Trigger_Reconnect("write_register", err);
                io_fail_streak.store(0);
            }
        }
    }
    else
    {
        io_fail_streak.store(0);
    }
    return ret; //成功时返回1，失败时返回-1.
}