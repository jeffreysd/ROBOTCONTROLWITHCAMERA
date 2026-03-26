#include <chrono>
#include <fstream>
#include <iomanip>

#include "debug.hpp"

void OutPut_Error_Log(std::string msg_)
{
    auto time_t = std::chrono::system_clock::to_time_t(std::chrono::system_clock::now());
    std::cout << "[Cimswxy] ";
    std::cout << std::put_time(std::localtime(&time_t), "%Y-%m-%d %H:%M:%S: ") << msg_ << std::endl;
    std::ofstream log_file("Cimswxy_Log", std::ios::app); // Open file in append mode
    if (log_file.is_open())
    {
        log_file << "[Cimswxy] ";
        auto time_t = std::chrono::system_clock::to_time_t(std::chrono::system_clock::now());
        log_file << std::put_time(std::localtime(&time_t), "%Y-%m-%d %H:%M:%S") << ": " << msg_ << std::endl;
        if (log_file.fail())
            std::cout << "写入失败!" << std::endl;
        log_file.close();
    }
    else
        std::cout << "无法打开文件!" << std::endl;
}

void Print_Data(Eigen::MatrixXd data_)
{
    std::ofstream log_file("trajectory.txt", std::ios::trunc); // Open file in append mode
    if (log_file.is_open())
    {
        for (int64_t i = 0; i < data_.rows(); i++)
        {
            for (int64_t j = 0; j < data_.cols(); j++)
                log_file << data_(i,j) << ", ";
            log_file << "\n";
        }
        log_file.close();
    }
}
void Print_Manipulator_Inverse_Solution(std::vector<std::vector<double>> target_theta_)
{
    std::cout << target_theta_.size() << "组逆解组成：" << std::endl << std::fixed;
    for (size_t i = 0; i < target_theta_.size(); i++)
    {
        for (size_t j = 0; j < target_theta_[i].size(); j++)
            std::cout << target_theta_[i][j] << ",   ";
        std::cout << std::endl;
    }
}