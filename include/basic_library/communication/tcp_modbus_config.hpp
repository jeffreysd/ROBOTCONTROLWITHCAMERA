#ifndef TCP_MODBUS_CONFIG_HPP
#define TCP_MODBUS_CONFIG_HPP
#include <iostream>

#define READ_ADDRESS 1001
#define READ_BYTES_NUMBER 100

#pragma pack(1)
struct PLCState
{
    uint8_t PLC_manual;     //PLC手动 M1001
    uint8_t PLC_auto;       //PLC自动 M1002
    uint8_t PLC_safe_err;   //PLC安全错误 M1003
    uint8_t PLC_err;        //PLC故障 M1004
    uint8_t PLC_warning;    //PLC故障 M1005

    // uint8_t M1006;->M1020
    uint8_t empty1[15];
    uint8_t allow_insert_cover_female; //允许插入母头上的防尘盖 D1021
    uint8_t allow_leave_cover_female;  //拆取防尘盖定位销打开，允许离开D1022
    uint8_t allow_put_cover;     //允许放防尘盖到放置位置D1023
    uint8_t allow_leave_coverfix;      //拆放防尘盖定位销，允许离开固定存放处D1024
    uint8_t allow_insert_male;     //允许装取公头，从放置公头位置D1025
    uint8_t allow_leave_male;    //装取公头定位销打开允许离开   放置公头位置D1026
    uint8_t allow_insert_male2female;  //允许装放公头  往母头上放D1027
    uint8_t allow_leave_malefemale;//対插结束，可以撤离 往母头上放D1028


    uint8_t empty2[2];

    
    uint8_t allow_insert_male_in_female;// M1031拆取公头允许，公母头从对接到拆下
    uint8_t allow_remove_male_from_female;// 1032允许拔出公头从母头上
    uint8_t allow_insert_male2fix;// 1033允许把公头放到架子上。
    uint8_t allow_leave_malefix; //允许机械臂离开固定公头位置1034
    uint8_t allow_get_cover; //允许去防尘盖放置位置取防尘盖1035
    uint8_t allow_remove_cover_fix; //允许带着防尘盖离开防尘盖固定位置1036
    uint8_t allow_put_cover2female; //允许放置防尘盖往母头上放1037
    uint8_t allow_leave_coverfemale; //允许离开带盖的母头1038

    // uint8_t M1039;
    // ……
    // uint8_t M1100;
    uint8_t empty3[62];
    uint16_t data_D1510;
};
struct RobotBitStateDir
{
    int robot_err = 1101;     //机器人错误 D1101
    int robot_origin = 1110;     //机器人在原点 

    int finish_insert_cover_female = 1121; //完成插入母头上的防尘盖 M1121
    int finish_leave_cover_female = 1122;  // 已经带着防尘盖离开母头M1122
    int finish_put_cover = 1123;     //带着防尘盖已经放到防尘盖到放置位置M1123
    int finish_leave_coverfix = 1124;      //已经离开防尘盖固定存放处M1124
    int finish_insert_male = 1125;     //到达公头位置M1125
    int finish_leave_male = 1126;    //已经带着公头离开公头放置处  M1126
    int finish_insert_male2female = 1127;  //带着公头已插进母头M1127
    int finish_leave_malefemale = 1128;//已经离开对插结束的公头母头 M1128
    
    int finish_insert_male_in_female = 1131;// M1131 已经插入 插好的公头母头
    int finish_remove_male_from_female = 1132;// 1132 已经从母头上拔出公头，公头母头已分离
    int finish_insert_male2fix = 1133;// 1133 公头放到架子上了。
    int finish_leave_malefix = 1134; // 机械臂已经离开固定公头位置1134
    int finish_get_cover = 1135;    //到了取防尘盖的地方1135
    int finish_remove_cover_fix = 1136; //已经带着防尘盖离开防尘盖固定位置1036
    int finish_put_cover2female = 1137; //带着防尘盖插进了母头1037
    int finish_leave_coverfemale = 1138; //离开了带盖的母头1038

};
struct RobotIntStateDir
{// 这些是机器人int状态的地址，读写随便，使用write_single_register写，read_holding_register读
    int robot_while_state = 1510;
    int requst_position = 1102; 
};
#pragma pack(1)

#endif