/**
 * @file ethercat_config.hpp
 * @brief 给IGH EtherCAT主站提供必须配置信息的文件。
 * @author Cimswxy (Cimswxy@gmail.com)
 * @date 2025-11-03
 * @copyright Copyright (c) 2025 Cimswxy
*/
#ifndef COOLDRIVER_RD_DATA_HPP
#define COOLDRIVER_RD_DATA_HPP
#include "ecrt.h"

#define VENDOR_ID 0x00000748
#define PRODUCT_CODE 0x0000000b
#define REVISION_NUMBER 0x00000002

#define SLAVE_NUMBER 2
#define MOTOR_PER_SLAVE 3

#define CYCLE_TIME 8000000//循环周期8ms
#define SHIFT_TIME 0

/* Master 0, Slave 0, "CoolDrive RD"
* Vendor ID:       0x00000748
* Product code:    0x0000000b
* Revision number: 0x00000002
*/
static const ec_pdo_entry_info_t slave_0_pdo_entries[] = {
    {0x6040, 0x00, 16}, /* Control Word */
    {0x607a, 0x00, 32}, /* Target Position */
    {0x6060, 0x00, 8}, /* Modes of Operation */
    {0x27fe, 0x00, 8}, /* DB1 */
    {0x6840, 0x00, 16}, /* Control Word */
    {0x687a, 0x00, 32}, /* Target Position */
    {0x6860, 0x00, 8}, /* Modes of Operation */
    {0x2ffe, 0x00, 8}, /* DB1 */
    {0x7040, 0x00, 16}, /* Control Word */
    {0x707a, 0x00, 32}, /* Target Position */
    {0x7060, 0x00, 8}, /* Modes of Operation */
    {0x37fe, 0x00, 8}, /* DB1 */
    {0x6041, 0x00, 16}, /* Status Word */
    {0x6064, 0x00, 32}, /* Position Actual Value */
    {0x6077, 0x00, 16}, /* Torque Actual Value */
    {0x6061, 0x00, 8}, /* Modes of Operation Display */
    {0x27ff, 0x00, 8}, /* DB2 */
    {0x603f, 0x00, 16}, /* Error Code */
    {0x60f4, 0x00, 32}, /* Following Error Actual Value */
    {0x6841, 0x00, 16}, /* Status Word */
    {0x6864, 0x00, 32}, /* Position Actual Value */
    {0x6877, 0x00, 16}, /* Torque Actual Value */
    {0x6861, 0x00, 8}, /* Modes of Operation Display */
    {0x2fff, 0x00, 8}, /* DB2 */
    {0x683f, 0x00, 16}, /* Error Code */
    {0x68f4, 0x00, 32}, /* Following Error Actual Value */
    {0x7041, 0x00, 16}, /* Status Word */
    {0x7064, 0x00, 32}, /* Position Actual Value */
    {0x7077, 0x00, 16}, /* Torque Actual Value */
    {0x7061, 0x00, 8}, /* Modes of Operation Display */
    {0x37ff, 0x00, 8}, /* DB2 */
    {0x703f, 0x00, 16}, /* Error Code */
    {0x70f4, 0x00, 32}, /* Following Error Actual Value */
};//最后一个必须也得加逗号，不然程序运行会报错。第一个是PDO index，第二个是PDO subindex，第三个是该PDO对应的字节数。

static const ec_pdo_info_t slave_0_pdos[] = {
    {0x1600, 4, slave_0_pdo_entries + 0}, /* 1st Receive PDO mapping */
    {0x1610, 4, slave_0_pdo_entries + 4}, /* 1st Receive PDO mapping */
    {0x1620, 4, slave_0_pdo_entries + 8}, /* 1st Receive PDO mapping */
    {0x1a00, 7, slave_0_pdo_entries + 12}, /* 1st Transmit PDO mapping */
    {0x1a10, 7, slave_0_pdo_entries + 19}, /* 1st Transmit PDO mapping */
    {0x1a20, 7, slave_0_pdo_entries + 26}, /* 1st Transmit PDO mapping */
};//第1个是该组PDO映射在哪个地址下，第二个是该组PDO有几个映射对象。第三个是该组PDO的地址，+后面的就是该组有几个对象。记得最后一个也得加逗号

static const ec_sync_info_t slave_0_syncs[] = {
    {0, EC_DIR_OUTPUT, 0, NULL, EC_WD_DISABLE},
    {1, EC_DIR_INPUT, 0, NULL, EC_WD_DISABLE},
    {2, EC_DIR_OUTPUT, 3, slave_0_pdos + 0, EC_WD_ENABLE},
    {3, EC_DIR_INPUT, 3, slave_0_pdos + 3, EC_WD_DISABLE},
    {0xff,EC_DIR_INVALID,0,0,EC_WD_DEFAULT}
};//第一个是SM的index，即SM0还是SM1还是SM2。其中SM2用于给从站发送命令，SM3用于接受从站数据。第二个参数即为发送还是接收，第三个参数即是上一个结构体中，属于发送部分有一个。第四个参数是地址，偏移量就是第三个参数。

/* Master 0, Slave 1, "CoolDrive RD"
* Vendor ID:       0x00000748
* Product code:    0x0000000b
* Revision number: 0x00000002
*/
static const ec_pdo_entry_info_t slave_1_pdo_entries[] = {
    {0x6040, 0x00, 16},
    {0x607a, 0x00, 32},
    {0x6060, 0x00, 8},
    {0x27fe, 0x00, 8},
    {0x6840, 0x00, 16},
    {0x687a, 0x00, 32},
    {0x6860, 0x00, 8},
    {0x2ffe, 0x00, 8},
    {0x7040, 0x00, 16},
    {0x707a, 0x00, 32},
    {0x7060, 0x00, 8},
    {0x37fe, 0x00, 8},
    {0x6041, 0x00, 16},
    {0x6064, 0x00, 32},
    {0x6077, 0x00, 16},
    {0x6061, 0x00, 8},
    {0x27ff, 0x00, 8},
    {0x603f, 0x00, 16},
    {0x60f4, 0x00, 32},
    {0x6841, 0x00, 16},
    {0x6864, 0x00, 32},
    {0x6877, 0x00, 16},
    {0x6861, 0x00, 8},
    {0x2fff, 0x00, 8},
    {0x683f, 0x00, 16},
    {0x68f4, 0x00, 32},
    {0x7041, 0x00, 16},
    {0x7064, 0x00, 32},
    {0x7077, 0x00, 16},
    {0x7061, 0x00, 8},
    {0x37ff, 0x00, 8},
    {0x703f, 0x00, 16},
    {0x70f4, 0x00, 32},
};

static const ec_pdo_info_t slave_1_pdos[] = {
    {0x1600, 4, slave_1_pdo_entries + 0},
    {0x1610, 4, slave_1_pdo_entries + 4},
    {0x1620, 4, slave_1_pdo_entries + 8},
    {0x1a00, 7, slave_1_pdo_entries + 12},
    {0x1a10, 7, slave_1_pdo_entries + 19},
    {0x1a20, 7, slave_1_pdo_entries + 26},
};

static const ec_sync_info_t slave_1_syncs[] = {
    {0, EC_DIR_OUTPUT, 0, NULL, EC_WD_DISABLE},
    {1, EC_DIR_INPUT, 0, NULL, EC_WD_DISABLE},
    {2, EC_DIR_OUTPUT, 3, slave_1_pdos + 0, EC_WD_ENABLE},
    {3, EC_DIR_INPUT, 3, slave_1_pdos + 3, EC_WD_DISABLE},
    {0xff,EC_DIR_INVALID,0,0,EC_WD_DEFAULT}
};

static const ec_sync_info_t *slave_sync[] = {
    slave_0_syncs,
    slave_1_syncs
    // 可以继续添加更多从站的同步信息
};

static unsigned int offset_temp = 0;
static const ec_pdo_entry_reg_t domain_regs[] = {
    {0, 0,  VENDOR_ID, PRODUCT_CODE, 0x6040, 0x00, &offset_temp, NULL},
    {0, 0,  VENDOR_ID, PRODUCT_CODE, 0x607a, 0x00, &offset_temp, NULL},
    {0, 0,  VENDOR_ID, PRODUCT_CODE, 0x6060, 0x00, &offset_temp, NULL},
    {0, 0,  VENDOR_ID, PRODUCT_CODE, 0x27fe, 0x00, &offset_temp, NULL},
    {0, 0,  VENDOR_ID, PRODUCT_CODE, 0x6840, 0x00, &offset_temp, NULL},
    {0, 0,  VENDOR_ID, PRODUCT_CODE, 0x687a, 0x00, &offset_temp, NULL},
    {0, 0,  VENDOR_ID, PRODUCT_CODE, 0x6860, 0x00, &offset_temp, NULL},
    {0, 0,  VENDOR_ID, PRODUCT_CODE, 0x2ffe, 0x00, &offset_temp, NULL},
    {0, 0,  VENDOR_ID, PRODUCT_CODE, 0x7040, 0x00, &offset_temp, NULL},
    {0, 0,  VENDOR_ID, PRODUCT_CODE, 0x707a, 0x00, &offset_temp, NULL},
    {0, 0,  VENDOR_ID, PRODUCT_CODE, 0x7060, 0x00, &offset_temp, NULL},
    {0, 0,  VENDOR_ID, PRODUCT_CODE, 0x37fe, 0x00, &offset_temp, NULL},
    {0, 0,  VENDOR_ID, PRODUCT_CODE, 0x6041, 0x00, &offset_temp, NULL},
    {0, 0,  VENDOR_ID, PRODUCT_CODE, 0x6064, 0x00, &offset_temp, NULL},
    {0, 0,  VENDOR_ID, PRODUCT_CODE, 0x6077, 0x00, &offset_temp, NULL},
    {0, 0,  VENDOR_ID, PRODUCT_CODE, 0x6061, 0x00, &offset_temp, NULL},
    {0, 0,  VENDOR_ID, PRODUCT_CODE, 0x27ff, 0x00, &offset_temp, NULL},
    {0, 0,  VENDOR_ID, PRODUCT_CODE, 0x603f, 0x00, &offset_temp, NULL},
    {0, 0,  VENDOR_ID, PRODUCT_CODE, 0x60f4, 0x00, &offset_temp, NULL},
    {0, 0,  VENDOR_ID, PRODUCT_CODE, 0x6841, 0x00, &offset_temp, NULL},
    {0, 0,  VENDOR_ID, PRODUCT_CODE, 0x6864, 0x00, &offset_temp, NULL},
    {0, 0,  VENDOR_ID, PRODUCT_CODE, 0x6877, 0x00, &offset_temp, NULL},
    {0, 0,  VENDOR_ID, PRODUCT_CODE, 0x6861, 0x00, &offset_temp, NULL},
    {0, 0,  VENDOR_ID, PRODUCT_CODE, 0x2fff, 0x00, &offset_temp, NULL},
    {0, 0,  VENDOR_ID, PRODUCT_CODE, 0x683f, 0x00, &offset_temp, NULL},
    {0, 0,  VENDOR_ID, PRODUCT_CODE, 0x68f4, 0x00, &offset_temp, NULL},
    {0, 0,  VENDOR_ID, PRODUCT_CODE, 0x7041, 0x00, &offset_temp, NULL},
    {0, 0,  VENDOR_ID, PRODUCT_CODE, 0x7064, 0x00, &offset_temp, NULL},
    {0, 0,  VENDOR_ID, PRODUCT_CODE, 0x7077, 0x00, &offset_temp, NULL},
    {0, 0,  VENDOR_ID, PRODUCT_CODE, 0x7061, 0x00, &offset_temp, NULL},
    {0, 0,  VENDOR_ID, PRODUCT_CODE, 0x37ff, 0x00, &offset_temp, NULL},
    {0, 0,  VENDOR_ID, PRODUCT_CODE, 0x703f, 0x00, &offset_temp, NULL},
    {0, 0,  VENDOR_ID, PRODUCT_CODE, 0x70f4, 0x00, &offset_temp, NULL},
    
    {0, 1,  VENDOR_ID, PRODUCT_CODE, 0x6040, 0x00, &offset_temp, NULL},
    {0, 1,  VENDOR_ID, PRODUCT_CODE, 0x607a, 0x00, &offset_temp, NULL},
    {0, 1,  VENDOR_ID, PRODUCT_CODE, 0x6060, 0x00, &offset_temp, NULL},
    {0, 1,  VENDOR_ID, PRODUCT_CODE, 0x27fe, 0x00, &offset_temp, NULL},
    {0, 1,  VENDOR_ID, PRODUCT_CODE, 0x6840, 0x00, &offset_temp, NULL},
    {0, 1,  VENDOR_ID, PRODUCT_CODE, 0x687a, 0x00, &offset_temp, NULL},
    {0, 1,  VENDOR_ID, PRODUCT_CODE, 0x6860, 0x00, &offset_temp, NULL},
    {0, 1,  VENDOR_ID, PRODUCT_CODE, 0x2ffe, 0x00, &offset_temp, NULL},
    {0, 1,  VENDOR_ID, PRODUCT_CODE, 0x7040, 0x00, &offset_temp, NULL},
    {0, 1,  VENDOR_ID, PRODUCT_CODE, 0x707a, 0x00, &offset_temp, NULL},
    {0, 1,  VENDOR_ID, PRODUCT_CODE, 0x7060, 0x00, &offset_temp, NULL},
    {0, 1,  VENDOR_ID, PRODUCT_CODE, 0x37fe, 0x00, &offset_temp, NULL},
    {0, 1,  VENDOR_ID, PRODUCT_CODE, 0x6041, 0x00, &offset_temp, NULL},
    {0, 1,  VENDOR_ID, PRODUCT_CODE, 0x6064, 0x00, &offset_temp, NULL},
    {0, 1,  VENDOR_ID, PRODUCT_CODE, 0x6077, 0x00, &offset_temp, NULL},
    {0, 1,  VENDOR_ID, PRODUCT_CODE, 0x6061, 0x00, &offset_temp, NULL},
    {0, 1,  VENDOR_ID, PRODUCT_CODE, 0x27ff, 0x00, &offset_temp, NULL},
    {0, 1,  VENDOR_ID, PRODUCT_CODE, 0x603f, 0x00, &offset_temp, NULL},
    {0, 1,  VENDOR_ID, PRODUCT_CODE, 0x60f4, 0x00, &offset_temp, NULL},
    {0, 1,  VENDOR_ID, PRODUCT_CODE, 0x6841, 0x00, &offset_temp, NULL},
    {0, 1,  VENDOR_ID, PRODUCT_CODE, 0x6864, 0x00, &offset_temp, NULL},
    {0, 1,  VENDOR_ID, PRODUCT_CODE, 0x6877, 0x00, &offset_temp, NULL},
    {0, 1,  VENDOR_ID, PRODUCT_CODE, 0x6861, 0x00, &offset_temp, NULL},
    {0, 1,  VENDOR_ID, PRODUCT_CODE, 0x2fff, 0x00, &offset_temp, NULL},
    {0, 1,  VENDOR_ID, PRODUCT_CODE, 0x683f, 0x00, &offset_temp, NULL},
    {0, 1,  VENDOR_ID, PRODUCT_CODE, 0x68f4, 0x00, &offset_temp, NULL},
    {0, 1,  VENDOR_ID, PRODUCT_CODE, 0x7041, 0x00, &offset_temp, NULL},
    {0, 1,  VENDOR_ID, PRODUCT_CODE, 0x7064, 0x00, &offset_temp, NULL},
    {0, 1,  VENDOR_ID, PRODUCT_CODE, 0x7077, 0x00, &offset_temp, NULL},
    {0, 1,  VENDOR_ID, PRODUCT_CODE, 0x7061, 0x00, &offset_temp, NULL},
    {0, 1,  VENDOR_ID, PRODUCT_CODE, 0x37ff, 0x00, &offset_temp, NULL},
    {0, 1,  VENDOR_ID, PRODUCT_CODE, 0x703f, 0x00, &offset_temp, NULL},
    {0, 1,  VENDOR_ID, PRODUCT_CODE, 0x70f4, 0x00, &offset_temp, NULL},
    {}
};//第一个参数是主站数量，一般都只有一个主站；第二个参数是从站数目，从0开始。第三个是vendor_id，第四个是product_code，第5、6是PDOindex和subindeix，第7个随便给个unsigned int变量即可，用不到。最后一个记得添加一个空的{}，不然运行程序会报错。

/**
 * @brief PDO解码结构体，用于从PDO数组中获得便于使用和阅读的电机相关信息。
 * @author Cimswxy (Cimswxy@gmail.com)
 * @date 2025-11-03
*/
#pragma pack(push, 1)
struct PDOSingleMotorOutPut
{
    uint16_t control_word;
    int32_t  target_position;
    int8_t   target_operation_mode;
    uint8_t  db1;
};
struct PDOSingleMotorInPut
{
    uint16_t status_word;
    int32_t  acutal_position_value;
    int16_t  acutal_torque_value;
    int8_t   current_operation_mode;
    uint8_t  db2;
    uint16_t error_code;
    int32_t  following_error_actual_value;
};
struct PDOSingleSlave
{
    PDOSingleMotorOutPut control[MOTOR_PER_SLAVE];
    PDOSingleMotorInPut sensor[MOTOR_PER_SLAVE];
};
struct PDOData
{
    PDOSingleSlave slave[SLAVE_NUMBER];
};
#pragma pack(pop)
#endif
