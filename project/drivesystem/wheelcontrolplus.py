#!/usr/bin/env python3
"""
wheelcontrol.py

ROS2 wheel control node for robot.

Node:       /wheelcontrol
Subscribe:  /wheel_command   sensor_msgs/JointState   velocity targets from system (rad/s)
Publish:    /wheel_state     sensor_msgs/JointState   actual pos/vel from encoders
            /wheel_desired   sensor_msgs/JointState   internal desired pos/vel + PWM effort
Hardware:   Encoder GPIO (via pigpio), Motor driver I2C (via smbus)

The control loop runs at SERVORATE (200 Hz) and each cycle:
  1. Reads encoder tick counts -> wheel positions (rad)
  2. Differentiates position -> wheel velocities (rad/s), optionally filtered
  3. Integrates desired velocity -> desired position (Euler), clamped to ERROR_MAX
  4. Limits the command velocity (V_MAX, A_MAX) with a timeout for stale commands
  5. Computes position-error feedback velocity (T_FBK)
  6. Maps final velocity to PWM via calibrated per-motor slope and deadzone offset
  7. Sends PWM to the motor driver
  8. Publishes actual and desired states at PUBLISHRATE (50 Hz)
"""
import math
import rclpy
import smbus
import traceback

from math import pi
import numpy as np

from project.drivesystem.encoder import Encoder
from project.drivesystem.driver  import Driver

from rclpy.node         import Node
from sensor_msgs.msg    import JointState
from std_msgs.msg       import Bool

from project.config import (
    T_FBK_MIN, T_FBK_MAX, T_FBK_K, T_FILTER, V_MAX, PWM_MAX, A_MAX, ERROR_MAX,
    PWM_PER_RADS_LEFT, PWM_PER_RADS_RIGHT, PWM_OFFSET_LEFT, PWM_OFFSET_RIGHT,
    FILTER_VEL, APPLY_FEEDBACK, FLIP_OVERFLOW, DYNAMIC_FEEDBACK,
    SERVORATE, PUBLISHRATE, PUBLISHCYCLE, EXPECTED_COMMAND_RATE, MOTOR_ALWAYS_ON,
    STATIONARY_GYRO_OFFSET_RECAL, STATIONARY_VEL_THRESH, STATIONARY_HOLD_SEC,
    GYRO_OFFSET_ALPHA,
)
from project.drivesystem.gyro import Gyro


#
#   Constants
#
# Left/right definitions
LEFT   = 0
RIGHT  = 1
MOTORS = 2

LEFTNAME  = 'leftwheel'
RIGHTNAME = 'rightwheel'
GYRONAME  = 'gyro'
MOTORNUM  = {LEFTNAME:LEFT, RIGHTNAME:RIGHT}
assert MOTORS == len(MOTORNUM)

COUNTS_PER_REV = 16     # magnetic disk (not wheel)
L_GEAR_RATIO   = 49.0   # gear ratio of the motor -- small disk : wheel
R_GEAR_RATIO   = 49.0



#
#   Utilities
#
def sat(x, limit):
    """Clamp x to [-limit, +limit]."""
    return min(max(x, -limit), limit)

def inflate(x, offset):
    """
    Add a deadzone offset in the direction of x.

    For |x| > 1.0, adds the offset so the output clears the motor's minimum
    drive threshold. Values with |x| <= 1.0 are passed through unchanged
    (treated as effectively zero / within deadband).
    """
    if   (x >  1.0): return (x + offset)
    elif (x < -1.0): return (x - offset)
    else:            return (x)


#
#   Wheel Control Node Class
#
class WheelControlNode(Node):
    def __init__(self, name):
        """Initialize the node, hardware interfaces, publishers, subscriber, and timer."""
        super().__init__(name)

        # Incoming commands.
        self.cmdvel  = [0.0, 0.0]
        self.cmdtime = [self.get_clock().now(), self.get_clock().now()]

        # Initialize any other state variables.
        self.pos =      np.array([0.0, 0.0])
        self.pos_prev = np.array([0.0, 0.0])
        self.pos_des =  np.array([0.0, 0.0])
        self.vel =      np.array([0.0, 0.0])
        self.vel_prev = np.array([0.0, 0.0])
        self.vel_des =  np.array([0.0, 0.0])
        self.pwm_des =  np.array([0.0, 0.0])

        self.pubcount = 0               # Publishing counter

        # Connect to the I2C bus #1.
        i2cbus = smbus.SMBus(1)

        # Initialize the I/O objects for the encoders/motors.
        self.encoder = Encoder()
        self.driver  = Driver(i2cbus)
        self.gyro    = Gyro(i2cbus)
        
        # Object variables.
        self.phi = 0.0
        self.omega = 0.0

        # Stationary detection state (dwell-gated).
        self.stationary_since  = None
        self.stationary        = False
        self.stationary_prev   = False   # for logging
        self.offset_at_entry   = 0.0     # gyro.offset when stationary latched

        # Create the publishers for the actual and (internal) desired velocities.
        self.pubdes  = self.create_publisher(JointState, 'wheel_desired', 10)
        self.pubact  = self.create_publisher(JointState, 'wheel_state',   10)
        self.pubstat = self.create_publisher(Bool,       'stationary',    10)

        # Create a subscriber to listen to wheel commands (velocity).
        self.subcmd = self.create_subscription(
            JointState, 'wheel_command', self.cb_cmdmsg, 10)

        # Create the timer to drive the node.
        self.lastnow = self.get_clock().now()
        self.timer   = self.create_timer(1/SERVORATE, self.cb_timer)
        rate         = 1e9 / self.timer.timer_period_ns
        self.dt      = None

        # Report and return.
        self.logger = self.get_logger()
        
        self.logger.info("Wheel control running at %fHz" % rate)
        self.logger.info(
            f"Fusion cfg: STATIONARY_VEL_THRESH={STATIONARY_VEL_THRESH} rad/s, "
            f"HOLD={STATIONARY_HOLD_SEC}s, OFFSET_RECAL={STATIONARY_GYRO_OFFSET_RECAL}, "
            f"ALPHA={GYRO_OFFSET_ALPHA}"
        )
        self.logger.info(f"Initial gyro offset: {self.gyro.offset:.5f} rad/s")
        

    def shutdown(self):
        """Stop the control timer and cleanly shut down the driver and encoders."""
        self.timer.destroy()

        # Clean up the low level.
        self.driver.shutdown()
        self.encoder.shutdown()

        # Finally, shut down the node.
        self.destroy_node()

    def cb_cmdmsg(self, msg):
        """
        Receive a /wheel_command JointState message and store the velocity targets.

        Called asynchronously by ROS. Records the arrival time so the control
        loop can zero the command if it goes stale (timeout = 1/EXPECTED_COMMAND_RATE).
        """
        assert len(msg.name) == len(msg.velocity), \
            "Wheel command msg name/velocity must have same length"

        # Note the current time (to timeout the command).
        now = self.get_clock().now()

        # Extract and save the velocity commands at this time.
        for i in range(len(msg.name)):
            mtr = MOTORNUM[msg.name[i]]
            # First set the velocity, then mark the time (so we don't
            # temporarily declare an old command as new).
            self.cmdvel[mtr]  = msg.velocity[i]
            self.cmdtime[mtr] = now
            
        # self.logger.info(f"Received command velcoity: {str(self.cmdvel)}")
        
    def _calc_mtr_pos(self, mtr: int) -> float:
        """Convert raw encoder tick count to wheel angle in radians."""
        count = self.encoder.left() if mtr == LEFT else self.encoder.right()
        gear_ratio = L_GEAR_RATIO if mtr == LEFT else R_GEAR_RATIO
        return count * (2 * pi / (COUNTS_PER_REV * gear_ratio))

    def _calc_mtr_vel(self, mtr: int) -> float:
        """
        Estimate wheel velocity (rad/s) from the position derivative.

        If FILTER_VEL is enabled, applies a first-order low-pass filter with
        time constant T_FILTER to reduce noise.
        """
        pos = self.pos[mtr]
        pos_prev = self.pos_prev[mtr]
        vel = (pos - pos_prev) / self.dt
        if FILTER_VEL:
            vel_prev = self.vel_prev[mtr]
            vel = vel_prev + self.dt / T_FILTER * (vel - vel_prev)
        return vel

    def update_pos(self):
        """Read encoder counts and update actual wheel positions (rad)."""
        for mtr in (LEFT, RIGHT):
            self.pos_prev[mtr] = self.pos[mtr]
            self.pos[mtr] = self._calc_mtr_pos(mtr)

    def update_vel(self):
        """Compute actual wheel velocities (rad/s) from position derivative."""
        for mtr in (LEFT, RIGHT):
            self.vel_prev[mtr] = self.vel[mtr]
            self.vel[mtr] = self._calc_mtr_vel(mtr)
            
    def update_pos_des(self):
        """
        Integrate the desired velocity by the loop timestep to update desired position using
        a first order Euler method.
        """
        for mtr in (LEFT, RIGHT):
            p = self.pos[mtr]
            p_des = self.pos_des[mtr]
            p_des += self.vel_des[mtr] * self.dt
            p_des = min(max(p_des, p - ERROR_MAX), p + ERROR_MAX)
            self.pos_des[mtr] = p_des
    
    def update_vel_des(self):
        """
        Get the command velocity and clamp it to the max velocity and acceleration bounds to
        update the internal desired velocity attribute.
        """
        for mtr in (LEFT, RIGHT):
            # Timeout: stop if no recent command
            age = (self.lastnow - self.cmdtime[mtr]).nanoseconds * 1e-9
            if age > 1 / EXPECTED_COMMAND_RATE:
                self.cmdvel[mtr] = 0.0

            # 1. Clamp the command velocity to the max velocity.
            v_des = sat(self.cmdvel[mtr], V_MAX)

            # 2. Clamp acceleration to A_MAX.
            dv = v_des - self.vel_des[mtr]
            max_dv = A_MAX * self.dt
            dv = sat(dv, max_dv)
            
            # 3. Update the desired velocity.
            self.vel_des[mtr] = self.vel_des[mtr] + dv
            
    def compute_feedback_vel(self):
        """
        Compute the feedback velocity based on the position error and the feedback time constant.
        
        If DYNAMIC_FEEDBACK is enabled, the time constant is adapted as:
            Tdyn = (T_FBK_MAX - T_FBK_MIN)e^(-k|v|) + T_FBK_MIN
        This makes the feedback stronger at higher speeds and weaker at low speeds.
        """
        v_fbk = [0.0, 0.0]
        if APPLY_FEEDBACK:
            for mtr in (LEFT, RIGHT):
                error = self.pos_des[mtr] - self.pos[mtr]
                error = sat(error, ERROR_MAX)  # limit the error to prevent extreme feedback
                
                # Use dynamic feedback time constant if enabled
                if DYNAMIC_FEEDBACK:
                    speed = abs(self.vel[mtr])
                    # Avoid division by zero: use T_FBK if velocity is too small
                    if speed > 1e-6:
                        t_fbk = (T_FBK_MAX - T_FBK_MIN) * math.exp(-T_FBK_K * speed) + T_FBK_MIN
                    else:
                        t_fbk = T_FBK_MIN
                else:
                    t_fbk = T_FBK_MIN
                
                v_fbk[mtr] = error / t_fbk
        return v_fbk
    
    def update_pwm_des(self, vel):
        """
        Convert final velocity (rad/s) to PWM commands for each motor.

        Applies per-motor calibrated slope (PWM_PER_RADS) and deadzone offset
        (PWM_OFFSET) via inflate(). 
        
        If FLIP_OVERFLOW is enabled and either
        motor would exceed PWM_MAX, the overflow is transferred to the other
        motor to preserve the relative difference. 
        
        Final values are clamped
        to +/-PWM_MAX and stored in self.pwm_des.
        """
        raw = [0.0, 0.0]
        for mtr in (LEFT, RIGHT):
            pwm_per_rads = PWM_PER_RADS_LEFT if mtr == LEFT else PWM_PER_RADS_RIGHT
            pwm = vel[mtr] * pwm_per_rads
            pwm_offset = PWM_OFFSET_LEFT if mtr == LEFT else PWM_OFFSET_RIGHT
            raw[mtr] = inflate(pwm, pwm_offset)


        # If either motor exceeds PWM_MAX, slow the other to preserve the difference.
        if FLIP_OVERFLOW:
            abs_pwm = [abs(raw[LEFT]), abs(raw[RIGHT])]
            if abs_pwm[LEFT] > PWM_MAX or abs_pwm[RIGHT] > PWM_MAX:
                if abs_pwm[LEFT] >= abs_pwm[RIGHT]:
                    overflow = abs_pwm[LEFT] - PWM_MAX
                    raw[LEFT] = PWM_MAX * (1 if raw[LEFT] > 0 else -1)
                    raw[RIGHT] -= overflow * (1 if raw[RIGHT] > 0 else -1)
                else:
                    overflow = abs_pwm[RIGHT] - PWM_MAX
                    raw[RIGHT] = PWM_MAX * (1 if raw[RIGHT] > 0 else -1)
                    raw[LEFT] -= overflow * (1 if raw[LEFT] > 0 else -1)

        for mtr in (LEFT, RIGHT):
            self.pwm_des[mtr] = sat(raw[mtr], PWM_MAX)
            
        # self.logger.info(f"Input vel into PWM mapping: {vel}, raw PWM before saturation: {str(raw)}, final PWM after saturation: {str(self.pwm_des)}")

    def cb_timer(self):
        """
        Main 200 Hz control loop callback.

        Each cycle: reads encoders -> estimates state -> computes desired state
        -> applies feedback -> maps to PWM -> drives motors -> publishes at 50 Hz.
        """
        # Grab the current time and measure dt.
        now = self.get_clock().now()
        self.dt  = (now - self.lastnow).nanoseconds * 1e-9
        self.lastnow = now
        assert self.dt > 0.0, f"Timer did not advance time (dt = {self.dt}s)!"

        # Update current position and velocity estimates via encoders
        self.update_pos()
        self.update_vel()

        # Update desired position and velocity based on command, time, and limits
        self.update_pos_des()
        self.update_vel_des()

        # Apply feedback
        v_fbk = self.compute_feedback_vel()
        v_final = [self.vel_des[LEFT] + v_fbk[LEFT], self.vel_des[RIGHT] + v_fbk[RIGHT]]
        
        # Update pwm_des based on vel_des and PWM limits/slope
        self.update_pwm_des(v_final)

        # Send the PWM.
        try:
            pwmL = self.pwm_des[LEFT]
            pwmR = self.pwm_des[RIGHT]
            if MOTOR_ALWAYS_ON:
                if abs(pwmL) < 5: pwmL = 5
                if abs(pwmR) < 5: pwmR = 5
            self.driver.pwm(pwmL, pwmR)
        except:
            self.logger.warn(f"Unable to command PWM of {self.pwm_des[LEFT]}, {self.pwm_des[RIGHT]} to the driver.")

        # Incorporate gyro readings.
        (self.omega, _) = self.gyro.read()
        self.phi += self.dt * self.omega

        # Detect stationary via filtered wheel vels (dwell-gated).
        below = (abs(self.vel[LEFT])  < STATIONARY_VEL_THRESH and
                 abs(self.vel[RIGHT]) < STATIONARY_VEL_THRESH)
        if below:
            if self.stationary_since is None:
                self.stationary_since = now
            elapsed = (now - self.stationary_since).nanoseconds * 1e-9
            self.stationary = elapsed >= STATIONARY_HOLD_SEC
        else:
            self.stationary_since = None
            self.stationary = False

        # Edge-triggered logs on stationary transitions.
        if self.stationary and not self.stationary_prev:
            self.offset_at_entry = self.gyro.offset
            if STATIONARY_GYRO_OFFSET_RECAL:
                self.logger.info(
                    f"[stationary] recal ON "
                    f"(offset={self.gyro.offset:.5f} rad/s)"
                )
            else:
                self.logger.info("[stationary], recal OFF")
        elif not self.stationary and self.stationary_prev:
            drift = self.gyro.offset - self.offset_at_entry
            self.logger.info(
                f"[moving] released; offset drift during stop: "
                f"{drift:+.5f} rad/s (offset now {self.gyro.offset:.5f})"
            )
        self.stationary_prev = self.stationary

        # self.omega is already offset-subtracted in gyro.read()
        # When truly stationary, residual = offset error (EMA over runs)
        # offset_new = offset_old + α * (omegaraw - offset_old)
        #            = (1 - α) * offset_old + α * omegaraw
        if STATIONARY_GYRO_OFFSET_RECAL and self.stationary:
            self.gyro.offset += GYRO_OFFSET_ALPHA * self.omega
            self.logger.info(f"gyro.offset: {self.gyro.offset}")

        # Publish /stationary.
        stat = Bool()
        stat.data = self.stationary
        self.pubstat.publish(stat)

        # Publish the actual and desired wheel states.  The number
        # position/velocity/efforts elements should either match the
        # number of names or be zero.
        self.pubcount = (self.pubcount + 1) % PUBLISHCYCLE
        if not self.pubcount:
            msg = JointState()
            msg.header.stamp = now.to_msg()

            msg.name         = [LEFTNAME,       RIGHTNAME,       GYRONAME]
            msg.position     = [self.pos[LEFT], self.pos[RIGHT], self.phi]
            msg.velocity     = [self.vel[LEFT], self.vel[RIGHT], self.omega]
            msg.effort       = []
            self.pubact.publish(msg)

            msg.name         = [LEFTNAME,           RIGHTNAME]
            msg.position     = [self.pos_des[LEFT], self.pos_des[RIGHT]]
            msg.velocity     = [self.vel_des[LEFT], self.vel_des[RIGHT]]
            msg.effort       = [self.pwm_des[LEFT], self.pwm_des[RIGHT]]
            
            self.pubdes.publish(msg)


#
#   Main Code
#
def main(args=None):
    # Initialize ROS.
    rclpy.init(args=args)

    # Instantiate the DEMO node.
    node = WheelControlNode('wheelcontrol')

    # Spin the node until interrupted.
    try:
        rclpy.spin(node)
    except BaseException as ex:
        print("Ending due to exception: %s" % repr(ex))
        traceback.print_exc()

    # Shutdown the node and ROS.
    node.shutdown()
    try:
        rclpy.shutdown()
    except Exception:
        pass

if __name__ == "__main__":
    main()
