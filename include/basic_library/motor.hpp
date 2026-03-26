/**
 * @file motor.hpp
 * @brief 提供电机类相关函数
 * @author Cimswxy (Cimswxy@gmail.com)
 * @date 2025-11-01
 * @copyright Copyright (c) 2025 Cimswxy
*/
#ifndef MOTOR_HPP
#define MOTOR_HPP
#include <cstdint>

/**
 * @brief 电机控制模式枚举类型
 * @author Cimswxy (Cimswxy@gmail.com)
 * @date 2025-11-01
*/
enum class MotorOperationMode
{
    profile_position,// 规划位置模式
    profile_velocity,// 规划速度模式
    profile_torque,// 规划力矩模式

    cyclic_synchronous_position,// 周期同步位置模式
    cyclic_synchronous_velocity,// 周期同步速度模式
    cyclic_synchronous_torque   // 周期同步力矩模式
};
/**
 * @brief 电机基本类，提供一些单个电机必须的参数，和相关函数。比如减速比、编码器分辨率、电机零位等，可以做编码器数值和输出轴弧度转换等操作。
 * @author Cimswxy (Cimswxy@gmail.com)
 * @date 2025-11-01
*/
class Motor
{
    private:
    MotorOperationMode motor_operation_mode = MotorOperationMode::cyclic_synchronous_position;

    int8_t rotation_direction = 1;
    double gear_ratio = 0;
    uint64_t encoder_resolution = 0;//编码器每圈数值
    int64_t motor_origin_encoder_value = 0;//电机零位时编码器数值
    
    public:
    /**
     * @brief Construct a new Motor object
     * @param motor_operation_mode_ 电机控制模式
     * @param rotation_direction_ 旋转方向，1或-1
     * @param gear_ratio_ 减速比
     * @param encoder_resolution_ 编码器分辨率，例如4096线编码器则这个参数就填4096，17位编码器则填2^17也即131072。
     * @param motor_origin_encoder_value_ 电机处于零位时所对应的编码器数值。
     * @author Cimswxy (Cimswxy@gmail.com)
     * @date 2025-11-01
    */
    Motor();
    Motor(MotorOperationMode motor_operation_mode_, int8_t rotation_direction_, double gear_ratio_,
        uint64_t encoder_resolution_, int64_t motor_origin_encoder_value_);
    ~Motor();

    int64_t Calculate_And_Set_motor_origin_encoder_value(double current_output_shaft_radian_, int64_t current_encoder_value_);
    double Calculate_output_shaft_radian(int64_t current_encoder_value_);
    int64_t Calculate_Target_Encoder_Value(double target_output_shaft_radian_);

    void Set_motor_operation_mode(MotorOperationMode target_motor_operation_mode_);
    void Set_rotation_direction(int8_t rotation_direction_);
    void Set_gear_ratio(double gear_ratio_);
    void Set_encoder_resolution(uint64_t encoder_resolution_);
    void Set_motor_origin_encoder_value(int64_t motor_origin_encoder_value_);

    MotorOperationMode Get_motor_operation_mode(void);
};

#endif