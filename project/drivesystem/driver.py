#!/usr/bin/env python3
"""
driver.py

Provides the Driver class for controlling the I2C motor driver board (addr 0x5D).

Create a Driver object to process the motor driver: Prepare and
send commands to the motor.
"""
import smbus
import sys
import time
import traceback

from itertools import chain


#
#   Constants
#
MTR_NUM_LEFT  = 0               # Motor numbers 0, 1.
MTR_NUM_RIGHT = 1
MTR_DIR_LEFT  = 1               # Motor forward direction (0 or 1).
MTR_DIR_RIGHT = 1


#
#   Driver Object
#
class Driver:
    """
    Left/right motor driver over I2C.

    Motor numbers (0 or 1) refer to channels on the driver board, not GPIO pins.
    """

    # I2C address and chip identity
    I2C_ADDR = 0x5D
    ID       = 0xA9

    # Register addresses
    REG_ID     = 0x01   # Read-only chip ID
    REG_MOTORA = 0x20   # Motor A command byte
    REG_MOTORB = 0x21   # Motor B command byte
    REG_ENABLE = 0x70   # 1 = enabled, 0 = disabled

    REG_MOTORX = {0: REG_MOTORA, 1: REG_MOTORB}

    def readReg(self, reg):
        return self.i2cbus.read_byte_data(self.I2C_ADDR, reg)

    def writeReg(self, reg, byte):
        self.i2cbus.write_byte_data(self.I2C_ADDR, reg, byte)

    def __init__(self, i2cbus,
                 motornumL  = MTR_NUM_LEFT,  directionL = MTR_DIR_LEFT,
                 motornumR  = MTR_NUM_RIGHT, directionR = MTR_DIR_RIGHT):
        """
        Connect to the motor driver and enable both motors.

        Verifies the chip ID over I2C, zeros both motor commands, then
        enables the driver. Raises an exception if the chip is not found.
        """
        self.i2cbus = i2cbus
        self.mtrL = motornumL
        self.dirL = directionL
        self.mtrR = motornumR
        self.dirR = directionR

        if (self.readReg(self.REG_ID) != self.ID):
            raise Exception("Motor Driver not connected!")
        print("Motor driver connected.")

        self.set_drive(0, 0, 0)
        self.set_drive(1, 0, 0)
        self.enable()
        print("Motors enabled.")

    def shutdown(self):
        """Zero both motors and disable the driver."""
        print("Disabling the motors...")
        self.set_drive(0, 0, 0)
        self.set_drive(1, 0, 0)
        self.disable()

    def enable(self):
        self.writeReg(self.REG_ENABLE, 1)

    def disable(self):
        self.writeReg(self.REG_ENABLE, 0)

    def set_drive(self, channel, reverse, value):
        """
        Write a single motor command register (SparkFun-compatible API).

        value is negated when reverse=False (the logic is inverted), then
        scaled to -127..127 (integer, rounds toward zero) and offset by 128
        so the wire byte is in [1, 255] with 128 = stopped.
        """
        if not reverse:
            value = -value
        value = 128 + min(max(int(value/2), -127), 127)
        self.writeReg(self.REG_MOTORX[channel], value)

    def pwm(self, pwmL, pwmR):
        """
        Set left and right motor PWM levels.

        Accepts floats; clamps to [-254, 253] before writing to avoid a
        hardware edge case at +/-255 (where the internal mapping wraps).

        Main public interface to command motor speeds.
        """
        pwmL = min(max(int(pwmL), -254), 253)
        pwmR = min(max(int(pwmR), -254), 253)
        self.set_drive(self.mtrL, self.dirL, pwmL)
        self.set_drive(self.mtrR, self.dirR, pwmR)


#
#   Main
#
def main(args=None):
    # Grab the I2C bus.
    i2cbus = smbus.SMBus(1)
    
    # Initialize the motor driver.
    driver = Driver(i2cbus)

    # Run while watching for exceptions.
    try:
        # No argumente means ramping.
        if len(sys.argv) == 1:
            print("Ramping positive/negative...")
            for pwm in chain(range(0,250,5),range(250,-250,-5),range(-250,0,5)):
                print("PWM on both motors = %3d" % pwm)
                driver.pwm(pwm, pwm)
                time.sleep(.02)

        # Two arguments means constant levels.
        elif len(sys.argv) == 3:
            (pwmL, pwmR) = (int(sys.argv[1]), int(sys.argv[2]))
            print("Constant PWM: left %d, right %d" % (pwmL, pwmR))
            while True:
                driver.pwm(pwmL, pwmR)
                time.sleep(.05)

        # Should no occur.
        else:
            print("Usage:")
            print("  No arguments: Ramp both motors positive/negative")
            print(" Two arguments: Constant left/right pwm levels")
            raise Exception("Illegal arguments")

    # Catch exceptions, so we can cleanly disable the motors.
    except BaseException as ex:
        print("Ending due to exception: %s" % repr(ex))
        traceback.print_exc()
    
    # Cleanup (disabling the motors).
    driver.shutdown()

if __name__ == "__main__":
    main()
