/**
 * @file debug.hpp
 * @brief 提供方便调试算法时所需的函数。
 * @author Cimswxy (Cimswxy@gmail.com)
 * @date 2025-11-01
 * @copyright Copyright (c) 2025 Cimswxy
*/
#ifndef DEBUG_HPP
#define DEBUG_HPP
#include <string>
#include <iostream>

#include "Eigen/Eigen"

/**
 * @brief 重载<<运算符，提供对std::vector<> temp;也能使用std::cout << temp;的方式输出。
 * @param os 
 * @param vec 
 * @return std::ostream& 
 * @author Cimswxy (Cimswxy@gmail.com)
 * @date 2025-11-04
*/
template<typename T>
std::ostream& operator<<(std::ostream& os, const std::vector<T>& vec)
{
    os << "[";
    bool first = true;
    for (const auto& element : vec)
    {
        if (!first)
            os << ", ";
        os << element;
        first = false;
    }
    os << "]";
    return os;
}
/**
 * @brief 提供将std::vector<> temp;转变为std::string的函数。
 * @param vec 
 * @return std::string 
 * @author Cimswxy (Cimswxy@gmail.com)
 * @date 2025-11-04
*/
template<typename T>
std::string Std_Vector_To_Std_String(const std::vector<T>& vec)
{
    std::ostringstream oss;
    oss << "[";
    for (size_t i = 0; i < vec.size(); ++i)
    {
        oss << vec[i];
        if (i != vec.size() - 1)
            oss << ", ";
    }
    oss << "]";
    return oss.str();
}

/**
 * @brief 输出错误信息到控制台，以及Cimswxy_Log这个文件中，其会被创建在程序运行根目录下。
 * @param msg_ 字符串类型，描述错误具体内容。
 * @author Cimswxy (Cimswxy@gmail.com)
 * @date 2025-11-01
*/
void OutPut_Error_Log(std::string msg_);



/**
 * @brief 输出规划结果。
 * @param data_ 由各个关节轴期望弧度构成的时间序列。
 * @author Cimswxy (Cimswxy@gmail.com)
 * @date 2025-11-01
*/
void Print_Data(Eigen::MatrixXd data_);
/**
 * @brief 输出机械臂运动学逆解。
 * @param target_theta_ 逆解期望关节。
 * @author Cimswxy (Cimswxy@gmail.com)
 * @date 2025-11-03
*/
void Print_Manipulator_Inverse_Solution(std::vector<std::vector<double>> target_theta_);
#endif