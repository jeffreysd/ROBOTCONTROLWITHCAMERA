#ifndef SUPER_IO_HPP
#define SUPER_IO_HPP
#include <cstdint>
#include <sys/io.h>

enum class GPIOPin : uint8_t
{
    in_0 = 10,
    in_1 = 23,
    in_2 = 80,
    in_3 = 81,
    out_0 = 36,
    out_1 = 37,
    out_2 = 86,
    out_3 = 87
};
class SuperIO
{
    private:
    uint16_t index_ioport;
    uint16_t data_ioport;
    uint16_t chip_id;
    uint16_t gpio_base_address;
    uint8_t watch_dog_timeout;

    uint16_t Read_Chip_ID(void);
    void Select_Logical_Device(void);
    

    public:
    SuperIO(uint8_t watch_dog_timeout_);
    ~SuperIO();

    void Config_Gpio_Pin(uint8_t gpio_pin_num_, bool in_or_out_);
    void Set_GPIO_Output(uint8_t gpio_pin_num_, bool high_or_low_);
    bool Get_GPIO_Input(uint8_t gpio_pin_num_);

    void Set_Watch_Dog_Timeout(uint8_t time_out_);
    void Start_Watch_Dog(void);
    void Refresh_Watch_Dog(void);
    void Stop_Watch_Dog(void);
};

#endif