#include <iostream>

#include "debug.hpp"
#include "super_io.hpp"

#define SIO_CHIP_ID_IT8728 0X8728
#define SIO_CHIP_ID_IT8786 0X8786
#define SIO_CHIP_ID_NCT6122 0XD2A3
#define SIO_CHIP_ID_NCT6126 0XD283
#define SIO_CHIP_ID_NCT6797 0XD451

uint16_t SuperIO::Read_Chip_ID(void)
{
    outb(0X20, index_ioport);
    uint8_t chip_id_msb = inb(data_ioport);
    if (chip_id_msb == 0xFF)
        return 0;
    
    outb(0X21, index_ioport);
    uint8_t chip_id_lsb = inb(data_ioport);
    return (chip_id_msb << 8) | chip_id_lsb;
}
void SuperIO::Select_Logical_Device(void)
{
    uint16_t logical_device = 0;
    switch (chip_id)
    {
        case SIO_CHIP_ID_IT8786:
        case SIO_CHIP_ID_IT8728:
        {
            logical_device = 0X07;
            break;
        }

        case SIO_CHIP_ID_NCT6122:
        case SIO_CHIP_ID_NCT6126:
        case SIO_CHIP_ID_NCT6797:
        {
            logical_device = 0X08;
            break;
        }

        default:{break;}
    }
    outb(0X07, index_ioport);
    if (inb(data_ioport) != logical_device)
    {
        outb(0X07, index_ioport);
        outb(logical_device, data_ioport);
    }
}



SuperIO::SuperIO(uint8_t watch_dog_timeout_) : watch_dog_timeout(watch_dog_timeout_)
{
    uint8_t chip_id_msb = 0;
    uint8_t chip_id_lsb = 0;
    if (ioperm(0X2E, 2, 1) != -1)
    {
        index_ioport = 0X2E;
        data_ioport = 0X2F;
        outb(0X87, index_ioport);
        outb(0X01, index_ioport);
        outb(0X55, index_ioport);
        outb(0X55, index_ioport);
        chip_id = Read_Chip_ID();
        if (chip_id == 0)
        {
            outb(index_ioport, 0X87);
            outb(index_ioport, 0X87);
            chip_id = Read_Chip_ID();
        }
    }
    if (chip_id == 0)
    {
        if (ioperm(0X4E, 2, 1) != -1)
        {
            index_ioport = 0X4E;
            data_ioport = 0X4F;
            outb(0X87, index_ioport);
            outb(0X01, index_ioport);
            outb(0X55, index_ioport);
            outb(0XAA, index_ioport);
            chip_id = Read_Chip_ID();
            if (chip_id == 0)
            {
                outb(index_ioport, 0x87);
                outb(index_ioport, 0x87);
                chip_id = Read_Chip_ID();
                if (chip_id == 0)
                {
                    /* code */
                }
            }
        }
        else
        {
            //此处报错
            return;
        }
    }
    switch (chip_id)
    {
        case SIO_CHIP_ID_IT8786:
        case SIO_CHIP_ID_IT8728:
        {
            if (watch_dog_timeout <= 0)
                return;
            
            Select_Logical_Device();
            outb(0X62, index_ioport);
            uint8_t gpio_base_addr_msb = inb(data_ioport);
            outb(0X63, index_ioport);
            uint8_t gpio_base_addr_lsb = inb(data_ioport);
            gpio_base_address = (gpio_base_addr_msb << 8) | gpio_base_addr_lsb;
            if ((gpio_base_address == 0x0000) || (gpio_base_address == 0xFFFF) || (ioperm(gpio_base_address, 8, 1) == -1))
                gpio_base_address = 0;
            
            Select_Logical_Device();
            outb(0X74, index_ioport);
            outb(0, data_ioport);
            outb(0X73, index_ioport);
            outb(watch_dog_timeout, data_ioport);
            break;
        }
        case SIO_CHIP_ID_NCT6122:
        case SIO_CHIP_ID_NCT6126:
        case SIO_CHIP_ID_NCT6797:
        {
            Select_Logical_Device();
            outb(0X30, index_ioport);
            uint8_t regval = inb(data_ioport);
            if (regval & ~0x01)
            {
                outb(0X30, index_ioport);
                outb(regval | 0x01, data_ioport);
            }


            Select_Logical_Device();
            outb(0X60, index_ioport);
            uint8_t gpio_base_addr_msb = inb(data_ioport);
            outb(0X61, index_ioport);
            uint8_t gpio_base_addr_lsb = inb(data_ioport);
            gpio_base_address = (gpio_base_addr_msb << 8) | gpio_base_addr_lsb;
            if ((gpio_base_address == 0x0000) && (gpio_base_address == 0xFFFF))
                gpio_base_address = 0;


            Select_Logical_Device();
            outb(0X30, index_ioport);
            outb(regval | 0x01, data_ioport);
            outb(0XF0, index_ioport);
            outb(0x06, data_ioport);
            outb(0XF2, index_ioport);
            regval = inb(data_ioport);
            regval = regval & (~0xc0); // clear bit6 and bit7
            outb(0XF2, index_ioport);
            outb(regval, data_ioport);
            break;
        }

        default:
        {
            gpio_base_address = 0;
            break;
        }
    }
}
SuperIO::~SuperIO()
{
    switch (chip_id)
    {
        case SIO_CHIP_ID_IT8786:
        case SIO_CHIP_ID_IT8728:
        {
            outb(0X02, index_ioport);
            outb(0X02, data_ioport);
            break;
        }

        case SIO_CHIP_ID_NCT6122:
        case SIO_CHIP_ID_NCT6126:
        case SIO_CHIP_ID_NCT6797:
        {
            outb(index_ioport, 0xAA);
            break;
        }

        default:{break;}
    }
    ioperm(0X2E, 2, 0);
    ioperm(0X4E, 2, 0);
}

void SuperIO::Config_Gpio_Pin(uint8_t gpio_pin_num_, bool in_or_out_)
{
    switch (chip_id)
    {
        case SIO_CHIP_ID_IT8786:
        case SIO_CHIP_ID_IT8728:
        {
            // to config gpio pin:
            //   1. select multi-function (global reg)
            //   2. enable simple io (ldn 7 reg)
            //   3. set input / output (ldn 7 reg)
            uint8_t regval = 0;
            uint8_t bitmask = 0;
            uint8_t gpio_port_num = gpio_pin_num_ / 10;
            uint8_t gpio_pin_order = gpio_pin_num_ % 10;
            uint8_t regnum_gpio_multifunction_selection = 0;
            uint8_t regnum_gpio_simple_io_enable = 0;
            uint8_t regnum_gpio_output_enable = 0;
            Select_Logical_Device();
            if (gpio_port_num == 1)
            {
                regnum_gpio_multifunction_selection = 0X25;
                regnum_gpio_simple_io_enable = 0xC0;
                regnum_gpio_output_enable = 0xC8;
            }
            else if (gpio_port_num == 2)
            {
                regnum_gpio_multifunction_selection = 0x26;
                regnum_gpio_simple_io_enable = 0xC1;
                regnum_gpio_output_enable = 0xC9;
            }
            else if (gpio_port_num == 3)
            {
                regnum_gpio_multifunction_selection = 0x27;
                regnum_gpio_simple_io_enable = 0xC2;
                regnum_gpio_output_enable = 0xCA;
            }
            else if (gpio_port_num == 4)
            {
                regnum_gpio_multifunction_selection = 0x28;
                regnum_gpio_simple_io_enable = 0xC3;
                regnum_gpio_output_enable = 0xCB;
            }
            else if (gpio_port_num == 5)
            {
                regnum_gpio_multifunction_selection = 0x29;
                regnum_gpio_simple_io_enable = 0xC4;
                regnum_gpio_output_enable = 0xCC;
            }
            outb(regnum_gpio_multifunction_selection, index_ioport);
            regval = inb(data_ioport);
            bitmask = 1 << gpio_pin_order;
            // GP56 and GP57 share the same bit
            if (gpio_pin_num_ == 56)
                bitmask = 1 << 7;
            
            if (!(regval & bitmask))
            {
                outb(regnum_gpio_multifunction_selection, index_ioport);
                outb(regval | bitmask, data_ioport);
            }
            
            // enable simple io
            outb(regnum_gpio_simple_io_enable, index_ioport);
            regval = inb(data_ioport);
            if (!(regval & bitmask))
            {
                outb(regnum_gpio_simple_io_enable, index_ioport);
                outb(regval | bitmask, data_ioport);
            }
            
            // set input / output
            outb(regnum_gpio_output_enable, index_ioport);
            regval = inb(data_ioport);
            if ((regval & bitmask) && (in_or_out_))
            {
                outb(regnum_gpio_output_enable, index_ioport);
                outb(regval & ~bitmask, data_ioport);
            }
            else if (!in_or_out_)
            {
                outb(regnum_gpio_output_enable, index_ioport);
                outb(regval | bitmask, data_ioport);
            }
            break;
        }
        default:{break;}
    }
}
void SuperIO::Set_GPIO_Output(uint8_t gpio_pin_num_, bool level_)
{
    uint8_t gpio_port_num = gpio_pin_num_/10;
    uint8_t gpio_pin_order = gpio_pin_num_%10;

    switch (chip_id)
    {
        case SIO_CHIP_ID_IT8786:
        case SIO_CHIP_ID_IT8728:
        {
            uint8_t bitmask = 0x01 << gpio_pin_order;
            uint8_t regval = inb(gpio_base_address + (gpio_port_num - 1));

            uint8_t pin_current_level = regval & bitmask;
            if (pin_current_level > 0)
                pin_current_level = 1;
            else
                pin_current_level = 0;
            
            if (pin_current_level != level_)
            {
                if (level_ == 1)
                    outb(regval | bitmask, gpio_base_address + (gpio_port_num - 1));
                else if (level_ == 0)
                    outb(regval & ~bitmask, gpio_base_address + (gpio_port_num - 1));
            }
            break;
        }

        case SIO_CHIP_ID_NCT6122:
        case SIO_CHIP_ID_NCT6126:
        case SIO_CHIP_ID_NCT6797:
        {
            uint8_t pin_current_level = 0;
            uint8_t regval = 0;
            regval = inb(gpio_base_address + 0);
            if (regval != gpio_port_num)
                outb(gpio_base_address + 0, gpio_port_num);
            
            regval = inb(gpio_base_address + 2);
            pin_current_level = (regval & (1 << gpio_pin_order)) > 0 ? 1 : 0;
            if (pin_current_level != level_)
            {
                uint8_t bitmask = 1 << gpio_pin_order;
                if (level_ == 1)
                    outb(gpio_base_address + 2, regval | bitmask);
                
                else if (level_ == 0)
                    outb(gpio_base_address + 2, regval & ~bitmask);
            }
            break;
        }

        default:{break;}
    }
}
bool SuperIO::Get_GPIO_Input(uint8_t gpio_pin_num_)
{
    uint8_t gpio_port_num = gpio_pin_num_/10;
    uint8_t gpio_pin_order = gpio_pin_num_%10;

    switch (chip_id)
    {
        case SIO_CHIP_ID_IT8786:
        case SIO_CHIP_ID_IT8728:
        {
            uint8_t regval = inb(gpio_base_address + (gpio_port_num - 1));
            if (regval & (0x01 << gpio_pin_order))
                return 1;
            else
                return 0;
            break;
        }

        case SIO_CHIP_ID_NCT6122:
        case SIO_CHIP_ID_NCT6126:
        case SIO_CHIP_ID_NCT6797:
        {
            uint8_t regval = 0;
            uint8_t bitmask = 1 << gpio_pin_order;
            regval = inb(gpio_base_address + 0);
            if (regval != gpio_port_num)
                outb(gpio_base_address + 0, gpio_port_num);
            
            regval = inb(gpio_base_address + 2);
            if (regval & bitmask)
                return 1;
            else
                return 0;
            break;
        }

        default:
        {
            return 0XFF;
            break;
        }
    }
}

void SuperIO::Set_Watch_Dog_Timeout(uint8_t time_out_)
{
    switch (chip_id)
    {
        case SIO_CHIP_ID_IT8786:
        case SIO_CHIP_ID_IT8728:
        {
            break;
        }

        case SIO_CHIP_ID_NCT6122:
        case SIO_CHIP_ID_NCT6126:
        case SIO_CHIP_ID_NCT6797:
        {
            break;
        }

        default:{break;}
    }
}
void SuperIO::Start_Watch_Dog(void)
{
    switch (chip_id)
    {
        case SIO_CHIP_ID_IT8786:
        case SIO_CHIP_ID_IT8728:
        {
            Select_Logical_Device();
            outb(0X72, index_ioport);
            outb(0XD0, data_ioport);
            break;
        }

        case SIO_CHIP_ID_NCT6122:
        case SIO_CHIP_ID_NCT6126:
        case SIO_CHIP_ID_NCT6797:
        {
            Select_Logical_Device();
            outb(0XF1, index_ioport);
            outb(watch_dog_timeout, data_ioport);
            break;
        }

        default:{break;}
    }
}
void SuperIO::Refresh_Watch_Dog(void)
{
    switch (chip_id)
    {
        case SIO_CHIP_ID_IT8786:
        case SIO_CHIP_ID_IT8728:
        {
            Stop_Watch_Dog();
            Set_Watch_Dog_Timeout(watch_dog_timeout);
            Start_Watch_Dog();
            break;
        }

        case SIO_CHIP_ID_NCT6122:
        case SIO_CHIP_ID_NCT6126:
        case SIO_CHIP_ID_NCT6797:
        {
            Stop_Watch_Dog();
            Start_Watch_Dog();
            break;
        }

        default:{break;}
    }
}
void SuperIO::Stop_Watch_Dog(void)
{
    switch (chip_id)
    {
        case SIO_CHIP_ID_IT8786:
        case SIO_CHIP_ID_IT8728:
        {
            Select_Logical_Device();
            outb(0X72, index_ioport);
            outb(0X00, data_ioport);
            break;
        }

        case SIO_CHIP_ID_NCT6122:
        case SIO_CHIP_ID_NCT6126:
        case SIO_CHIP_ID_NCT6797:
        {
            Select_Logical_Device();
            outb(0XF1, index_ioport);
            outb(0, data_ioport);
            break;
        }

        default:{break;}
    }
}