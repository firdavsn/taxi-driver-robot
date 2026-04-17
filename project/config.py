"""
config.py

This file contains the configuration parameters for the project.

There are several sections in this file corresponding to different components of the project.
The sections are as follows:
1. Wheel Control: Parameters for the wheel control system, including time constants and settings
2. Odometry: Configuration settings for the odometry fusion
"""

#################################################################################
########################### Wheel Control Parameters ############################
#################################################################################

# Time Constants
T_FBK          = 0.1    # time constant for position feedback (seconds)
T_FILTER       = 0.2   # time constant for velocity low-pass filter (seconds)

# Parameters for Converting from Desired Velocity to PWM
PWM_PER_RADS_LEFT   = 1/(0.02055*4)     # slope to convert from rad/s to left wheel PWM (PWM per rad/s)
PWM_PER_RADS_RIGHT  = 1/(0.0231*4)     # slope to convert from rad/s to right wheel PWM (PWM per rad/s)
PWM_OFFSET_LEFT     = 74.675     # avg deadband where PWM is too low to move the left wheel (PWM)
PWM_OFFSET_RIGHT    = 67.575     # avg deadband where PWM is too low to move the right wheel (PWM)

# Limits Imposed in Desired Velocity
PWM_MAX             = 250    # max PWM value
PWM_MAX_V           = 225    # max PWM value for velocity commands (lower than PWM_MAX to leave room for feedback corrections)
V_MAX_LEFT          = (PWM_MAX_V-PWM_OFFSET_LEFT)/PWM_PER_RADS_LEFT   # max velocity for left wheel (rad/s)
V_MAX_RIGHT         = (PWM_MAX_V-PWM_OFFSET_RIGHT)/PWM_PER_RADS_RIGHT   # max velocity for right wheel (rad/s)
V_MAX               = min(V_MAX_LEFT, V_MAX_RIGHT)   # max velocity for either wheel (rad/s)
A_MAX               = V_MAX     # max acceleration (going from 0 to v_max in 1 second) (rad/s^2)
ERROR_MAX           = 1   # max position error for feedback (radians)
MOTOR_ALWAYS_ON     = True

# Control Settings
FILTER_VEL = True  # whether to low-pass filter velocity measurements
APPLY_FEEDBACK = True  # whether to apply position feedback to velocity command
FLIP_OVERFLOW = False # whether to manage overflows in commands by shifting the overflow to the other wheel

# Desired loop rates
SERVORATE    = 200.0 # The rate at which the wheel control loop runs (Hz)
PUBLISHRATE  =  50.0 # The rate at which the wheel control node publishes its state (Hz)
PUBLISHCYCLE = int(SERVORATE / PUBLISHRATE) # Number of control cycles between publishes
EXPECTED_COMMAND_RATE = 4.0 # Expected rate of incoming velocity commands (Hz) (used for timeout)


#################################################################################
########################### Odometry Parameters #################################
#################################################################################

USE_GYRO_FOR_HEADING = True # True => Only gyro heading; False => Only encoders