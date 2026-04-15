#!/usr/bin/env python3
"""
gyro.py

Gyro object to read the gyroscope from the IMU. Uses the I2C bus, so must
share a node w/ driver.py.
"""
import math
import smbus
import time


# FIXME: You will  want to adjust this for your IMU.
GYRO_SCALE_ADJUSTMENT = 1.0     # Multiplicative scale adjustment

# FIXME: Set to an acceptable value
GYRO_CAL_STD_THRESHOLD = 0.01   # STD threshold for cal to pass

GYRO_CAL_SAMPLES = 400          # num cal samples
GYRO_CAL_DT      = 0.005        # sample dt [s] (200 Hz)


class Gyro:
    """IMU gyroscope interface over I2C (MPU-6050-style register map)."""

    # I2C Definitions and Communication
    I2C_ADDR = 0x68             # I2C Device Number

    REG_CONFIG   = 0x1A         # Register to set configuration
    REG_GYROCFG  = 0x1B         # Register to set gyro config
    REG_GYROX    = 0x43         # Registers to read gyro X axis
    REG_GYROY    = 0x45         # Registers to read gyro Y axis
    REG_GYROZ    = 0x47         # Registers to read gyro Z axis
    REG_PWRMGMT1 = 0x6B         # Register to set power management
    REG_ADDR     = 0x75         # Register reporting I2C address

    def readReg(self, reg: int) -> int:
        """Read one I2C reg; retry on failure (init-time use only).

        Args:    reg — register address.
        Returns: byte value at reg.
        """
        while True:
            try:
                result = self.i2cbus.read_byte_data(self.I2C_ADDR, reg)
                return result
            except:
                print("Gyro ReadReg(0x%02x) failed.  Retrying..." % reg)
                time.sleep(0.05)

    def writeReg(self, reg: int, byte: int) -> None:
        """Write one I2C reg; retry on failure (init-time use only).

        Args: reg — register address; byte — value to write.
        """
        while True:
            try:
                self.i2cbus.write_byte_data(self.I2C_ADDR, reg, byte)
                return
            except:
                print("Gyro WriteReg(0x%02x, 0x%02x) failed.  Retrying..." %
                      (reg, byte))
                time.sleep(0.05)

    def readRegList(self, reg: int, N: int) -> list[int]:
        """Burst-read N I2C regs starting at reg; no retry.

        Args:    reg — start addr; N — num bytes.
        Returns: list of N bytes.
        """
        return self.i2cbus.read_i2c_block_data(self.I2C_ADDR, reg, N)

    def writeRegList(self, reg: int, bytelist: list[int]) -> None:
        """Burst-write bytelist to I2C regs starting at reg; no retry.

        Args: reg — start addr; bytelist — bytes to write.
        """
        self.i2cbus.write_i2c_block_data(self.I2C_ADDR, reg, bytelist)


    def __init__(self, i2cbus: smbus.SMBus, range: float = math.radians(500.0),
                 scale: float = GYRO_SCALE_ADJUSTMENT) -> None:
        """Init I2C, configure IMU, set range, calibrate offset.

        Args: i2cbus — open smbus.SMBus; range — full-scale [rad/s];
              scale — multiplicative scale adjustment.
        """
        self.i2cbus = i2cbus

        # Confirm IMU + gyro are reachable.
        if (self.readReg(self.REG_ADDR) != self.I2C_ADDR):
            raise Exception("IMU not connected!")

        # Clock src = gyro Z (more precise).
        self.writeReg(self.REG_PWRMGMT1, 0x03)

        # LPF @ 42 Hz -> sample >= 42 Hz to avoid aliasing.
        self.writeReg(self.REG_CONFIG, 0x03)

        # Settle setup + filter change.
        time.sleep(0.05)

        # Gyro full-range (default 500 deg/s).
        self.setrange(range)

        # Hard-coded scale + calibrated offset.
        self.scale  = scale
        self.offset = self.calibrate()

        # Seed reading as zero.
        self.reading = (0.0, False)

        print("Gyro enabled.")

    def shutdown(self) -> None:
        """Cleanup (no-op)."""
        pass


    def setrange(self, range: float) -> None:
        """Set gyro full range [rad/s]; snapped to 250/500/1000/2000 deg/s.

        Args: range — requested full-scale [rad/s].
        """
        # Select range (must be 250, 500, 1000, or 2000 deg/s).
        rangenum = int(math.ceil(math.log2(range / math.radians(250.0))))
        rangenum = min(max(rangenum, 0), 3)

        # Actual range + write.
        self.range = math.radians(250.0) * (2 ** rangenum)
        self.writeReg(self.REG_GYROCFG, rangenum << 3)

        # Let change settle before next sample.
        time.sleep(0.01)

        print("Setting gyro full range to %.3f rad/sec (%.0f deg/sec)"
              % (self.range, math.degrees(self.range)))

    def calibrate(self, N: int = GYRO_CAL_SAMPLES) -> float:
        """Measure gyro offset over N stationary samples; fail if std > threshold.

        Args:    N — num samples.
        Returns: mean offset [rad/s].
        Raises:  Exception if sample std > GYRO_CAL_STD_THRESHOLD (implies motion).
        """
        print("Measuring the gyro offset - please put down/don't move")

        # Grab samples.
        cnt  = 0
        sum  = 0.0
        sum2 = 0.0
        while (cnt < N):
            # Skip bad reads.
            try:
                (speed, _) = self.readraw()
                cnt  = cnt  + 1
                sum  = sum  + speed
                sum2 = sum2 + speed**2
            except:
                print("Bad Gyro read during calibration.  Skipping.")

            # Next-sample delay.
            time.sleep(GYRO_CAL_DT)
        avg = sum/cnt
        std = math.sqrt((sum2 - cnt*avg**2)/(cnt-1))

        # Check std vs accept limit; excess implies motion.
        stdlim = GYRO_CAL_STD_THRESHOLD
        print("Gyro offset %.3f rad/sec (std %.3f <= %.3f limit)"
              % (avg, std, stdlim))
        if (std > stdlim):
            raise Exception("IMU was held or moving during gyro calibration")

        # Offset = mean reading.
        return avg


    def readraw(self) -> tuple[float, bool]:
        """Raw gyro Z reading (offset NOT removed).

        Returns: (omegaraw [rad/s], saturated).
        """
        # Grab the high (first) and low byte (second) in one read.
        bytes = self.readRegList(self.REG_GYROZ, 2)

        # Convert into a signed 16bit number.
        value = (bytes[0] << 8) | bytes[1]
        if (value & 0x8000): value -= 0x10000

        # Check for saturation.
        saturated = ((value > 32700) or (value < -32700))

        # Convert into rad/sec.
        omegaraw = (value / 0x8000) * self.range * self.scale

        # Return the speed and saturation flag.
        return (omegaraw, saturated)


    def read(self) -> tuple[float, bool]:
        """Offset-corrected gyro Z reading; returns last valid on read failure.

        Returns: (omega [rad/s], saturated).
        """
        # Place the code in a try statement, in case the read fails.
        try:
            # Take the reading.
            (omega, saturated) = self.readraw()

            # Subtract offset + save.
            self.reading = (omega - self.offset, saturated)

        except:
            # Do not update the reading.
            print("Bad Gyro read.  Returning last valid measurement.")

        # (speed, sat flag)
        return self.reading


def main(args: list[str] | None = None) -> None:
    """Standalone test: open I2C, init Gyro, print readings @ 10 Hz."""
    i2cbus = smbus.SMBus(1)

    # gyro = Gyro(i2cbus, range=math.radians(200.0))
    gyro = Gyro(i2cbus)

    try:
        while True:
            (omega, sat) = gyro.read()
            print("GyroZ = %7.3f rad/sec (sat = %d) " % (omega, sat))
            time.sleep(0.1)
    except:
        print("Breaking the loop...")

    gyro.shutdown()


if __name__ == "__main__":
    main()
