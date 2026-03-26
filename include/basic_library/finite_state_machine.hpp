#ifndef FINITE_STATE_MACHINE_HPP
#define FINITE_STATE_MACHINE_HPP
#include <map>
#include <mutex>
#include <atomic>
#include <thread>
#include <chrono>
#include <vector>
#include <iostream>
#include <functional>
#include <condition_variable>

// 任务结构体
template<typename StateEnum>
struct Task
{
    std::function<void()> function;  // 绑定的外部函数
    StateEnum start_flag;            // 任务开始标志
    StateEnum end_flag;              // 任务结束标志
    bool is_executed;                // 标记是否已执行
    
    Task(std::function<void()> func, StateEnum start, StateEnum end) : function(func), start_flag(start), end_flag(end), is_executed(false) {}
};

// 状态机类模板
template<typename StateEnum>
class StateMachine
{
    private:
    std::atomic<bool> running_;                           // 运行标志
    std::atomic<StateEnum> current_state_;               // 当前状态
    std::vector<Task<StateEnum>> task_pool_;             // 任务池
    std::map<StateEnum, std::vector<Task<StateEnum>*>> state_tasks_; // 状态对应的任务
    
    std::thread monitor_thread_;                         // 监控线程
    std::mutex task_mutex_;                              // 任务互斥锁
    std::condition_variable cv_;                         // 条件变量
    
    // 监控循环
    void monitorLoop();
    // 检查并执行任务
    void checkAndExecuteTasks();

    public:
    StateMachine(StateEnum initial_state = static_cast<StateEnum>(0));
    ~StateMachine();
    
    // 添加任务到任务池
    void addTask(std::function<void()> func, StateEnum start_flag, StateEnum end_flag);
    // 设置当前状态
    void setCurrentState(StateEnum new_state);
    // 获取当前状态
    StateEnum getCurrentState() const;
    
    // 开始运行
    void start();
    // 停止运行
    void stop();
    
    // 获取任务池中的任务数量
    size_t getTaskCount() const;
    // 获取特定状态下的任务数量
    size_t getStateTaskCount(StateEnum state) const;
};

// 模板类的实现需要放在头文件中
template<typename StateEnum>
StateMachine<StateEnum>::StateMachine(StateEnum initial_state) : running_(false), current_state_(initial_state)
{
    running_ = true;
    monitor_thread_ = std::thread(&StateMachine<StateEnum>::monitorLoop, this);
}

template<typename StateEnum>
StateMachine<StateEnum>::~StateMachine()
{
    running_ = false;
    cv_.notify_one();
    if (monitor_thread_.joinable()) {
        monitor_thread_.join();
    }
}

template<typename StateEnum>
void StateMachine<StateEnum>::addTask(std::function<void()> func, StateEnum start_flag, StateEnum end_flag)
{
    std::lock_guard<std::mutex> lock(task_mutex_);
    task_pool_.emplace_back(func, start_flag, end_flag);
    
    // 按开始标志组织任务
    state_tasks_[start_flag].push_back(&task_pool_.back());
}

template<typename StateEnum>
void StateMachine<StateEnum>::setCurrentState(StateEnum new_state) {
    current_state_ = new_state;
    cv_.notify_one(); // 通知监控线程状态变化
}

template<typename StateEnum>
StateEnum StateMachine<StateEnum>::getCurrentState() const {
    return current_state_;
}

template<typename StateEnum>
void StateMachine<StateEnum>::start() {
    running_ = true;
    cv_.notify_one();
}

template<typename StateEnum>
void StateMachine<StateEnum>::stop() {
    running_ = false;
    cv_.notify_one();
}

template<typename StateEnum>
size_t StateMachine<StateEnum>::getTaskCount() const {
    return task_pool_.size();
}

template<typename StateEnum>
size_t StateMachine<StateEnum>::getStateTaskCount(StateEnum state) const {
    auto it = state_tasks_.find(state);
    if (it != state_tasks_.end()) {
        return it->second.size();
    }
    return 0;
}

template<typename StateEnum>
void StateMachine<StateEnum>::monitorLoop() {
    while (true) {
        // 等待1秒或收到通知
        std::unique_lock<std::mutex> lock(task_mutex_);
        cv_.wait_for(lock, std::chrono::seconds(1), [this]() {
            return !running_; // 如果停止运行，立即唤醒
        });
        
        if (!running_) {
            break; // 退出循环
        }
        
        // 检查并执行任务
        checkAndExecuteTasks();
    }
}

template<typename StateEnum>
void StateMachine<StateEnum>::checkAndExecuteTasks() {
    StateEnum current_state = current_state_;
    
    // 查找当前状态下的所有任务
    auto it = state_tasks_.find(current_state);
    if (it != state_tasks_.end()) {
        for (auto& task_ptr : it->second) {
            if (!task_ptr->is_executed) {
                // 执行任务
                std::cout << "Executing task for state: " << static_cast<int>(current_state) << std::endl;
                task_ptr->function();
                task_ptr->is_executed = true;
                
                // 如果定义了结束标志，可以在这里处理状态转换
                if (task_ptr->end_flag != current_state) {
                    // 这里可以根据需要自动转换状态
                    // setCurrentState(task_ptr->end_flag);
                }
            }
        }
    }
}

#endif