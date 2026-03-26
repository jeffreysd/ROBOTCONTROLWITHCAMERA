#include <iostream>
#include<numbers>

#include "motor.hpp"
#include "debug.hpp"
#include "cimswxy_math.hpp"

Motor::Motor(){}
Motor::Motor(MotorOperationMode motor_operation_mode_, int8_t rotation_direction_, double gear_ratio_, uint64_t encoder_resolution_, int64_t motor_origin_encoder_value_)
{
    motor_operation_mode = motor_operation_mode_;
    rotation_direction = rotation_direction_;
    gear_ratio = gear_ratio_;
    encoder_resolution = encoder_resolution_;
    motor_origin_encoder_value = motor_origin_encoder_value_;
}
Motor::~Motor(){}

int64_t Motor::Calculate_And_Set_motor_origin_encoder_value(double current_output_shaft_radian_, int64_t current_encoder_value_)
{
    if ((gear_ratio == 0) || (encoder_resolution == 0))
        OutPut_Error_Log("Motor: The motor param has not been initialized.");
    motor_origin_encoder_value = current_encoder_value_ - (current_output_shaft_radian_*gear_ratio*encoder_resolution*rotation_direction / (2*std::numbers::pi));
    return motor_origin_encoder_value;
}
double Motor::Calculate_output_shaft_radian(int64_t current_encoder_value_)
{
    if ((gear_ratio == 0) || (encoder_resolution == 0))
        OutPut_Error_Log("Motor: The motor param has not been initialized.");
    return (2*std::numbers::pi*rotation_direction*(current_encoder_value_-motor_origin_encoder_value)) / (gear_ratio*encoder_resolution);
}
int64_t Motor::Calculate_Target_Encoder_Value(double target_output_shaft_radian_)
{
    if ((gear_ratio == 0) || (encoder_resolution == 0))
        OutPut_Error_Log("Motor: The motor param has not been initialized.");
    return (target_output_shaft_radian_*gear_ratio*encoder_resolution*rotation_direction / (2*std::numbers::pi)) + motor_origin_encoder_value;
}

void Motor::Set_motor_operation_mode(MotorOperationMode target_motor_operation_mode_){motor_operation_mode = target_motor_operation_mode_;}
void Motor::Set_rotation_direction(int8_t rotation_direction_){rotation_direction = rotation_direction_;}
void Motor::Set_gear_ratio(double gear_ratio_){gear_ratio = gear_ratio_;}
void Motor::Set_encoder_resolution(uint64_t encoder_resolution_){encoder_resolution = encoder_resolution_;}
void Motor::Set_motor_origin_encoder_value(int64_t motor_origin_encoder_value_){motor_origin_encoder_value = motor_origin_encoder_value_;}


MotorOperationMode Motor::Get_motor_operation_mode(void){return motor_operation_mode;}