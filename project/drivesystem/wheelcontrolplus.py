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

from project.config import WHEEL_CONTROL_PLUS_CONFIG, ENCODER_CONFIG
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
        self.timer   = self.create_timer(
            1/WHEEL_CONTROL_PLUS_CONFIG.servo_rate_hz, self.cb_timer)
        rate         = 1e9 / self.timer.timer_period_ns
        self.dt      = None

        # Report and return.
        self.logger = self.get_logger()

        self.logger.info("Wheel control running at %fHz" % rate)
        self.logger.info(
            f"Fusion cfg: vel_thresh={WHEEL_CONTROL_PLUS_CONFIG.stationary.vel_thresh_rads} rad/s, "
            f"hold={WHEEL_CONTROL_PLUS_CONFIG.stationary.hold_sec}s, "
            f"offset_recal={WHEEL_CONTROL_PLUS_CONFIG.stationary_gyro_offset_recal}, "
            f"alpha={WHEEL_CONTROL_PLUS_CONFIG.gyro_offset_alpha}"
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
        gear_ratio = (ENCODER_CONFIG.l_gear_ratio if mtr == LEFT
                      else ENCODER_CONFIG.r_gear_ratio)
        return count * (2 * pi / (ENCODER_CONFIG.counts_per_rev * gear_ratio))

    def _calc_mtr_vel(self, mtr: int) -> float:
        """
        Estimate wheel velocity (rad/s) from the position derivative.

        If filter_vel is enabled, applies a first-order low-pass filter with
        time constant t_filter_s to reduce noise.
        """
        pos = self.pos[mtr]
        pos_prev = self.pos_prev[mtr]
        vel = (pos - pos_prev) / self.dt
        if WHEEL_CONTROL_PLUS_CONFIG.filter_vel:
            vel_prev = self.vel_prev[mtr]
            vel = vel_prev + self.dt / WHEEL_CONTROL_PLUS_CONFIG.t_filter_s * (vel - vel_prev)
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
        emax = WHEEL_CONTROL_PLUS_CONFIG.error_max_rad
        for mtr in (LEFT, RIGHT):
            p = self.pos[mtr]
            p_des = self.pos_des[mtr]
            p_des += self.vel_des[mtr] * self.dt
            p_des = min(max(p_des, p - emax), p + emax)
            self.pos_des[mtr] = p_des
    
    def update_vel_des(self):
        """
        Get the command velocity and clamp it to the max velocity and acceleration bounds to
        update the internal desired velocity attribute.
        """
        v_max = WHEEL_CONTROL_PLUS_CONFIG.v_max_rads
        a_max = WHEEL_CONTROL_PLUS_CONFIG.a_max_rads2
        cmd_timeout = 1 / WHEEL_CONTROL_PLUS_CONFIG.expected_cmd_rate_hz
        for mtr in (LEFT, RIGHT):
            # Timeout: stop if no recent command
            age = (self.lastnow - self.cmdtime[mtr]).nanoseconds * 1e-9
            if age > cmd_timeout:
                self.cmdvel[mtr] = 0.0

            # 1. Clamp the command velocity to the max velocity.
            v_des = sat(self.cmdvel[mtr], v_max)

            # 2. Clamp acceleration to a_max.
            dv = v_des - self.vel_des[mtr]
            max_dv = a_max * self.dt
            dv = sat(dv, max_dv)

            # 3. Update the desired velocity.
            self.vel_des[mtr] = self.vel_des[mtr] + dv

    def compute_feedback_vel(self):
        """Compute feedback vel from pos error: v_fbk = error / t_fbk_s."""
        v_fbk = [0.0, 0.0]
        if WHEEL_CONTROL_PLUS_CONFIG.apply_feedback:
            emax = WHEEL_CONTROL_PLUS_CONFIG.error_max_rad
            t_fbk = WHEEL_CONTROL_PLUS_CONFIG.t_fbk_s
            for mtr in (LEFT, RIGHT):
                error = self.pos_des[mtr] - self.pos[mtr]
                error = sat(error, emax)  # limit the error to prevent extreme feedback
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
        pwm_max = WHEEL_CONTROL_PLUS_CONFIG.pwm_max
        raw = [0.0, 0.0]
        for mtr in (LEFT, RIGHT):
            mc = (WHEEL_CONTROL_PLUS_CONFIG.left if mtr == LEFT
                  else WHEEL_CONTROL_PLUS_CONFIG.right)
            pwm = vel[mtr] * mc.pwm_per_rads
            raw[mtr] = inflate(pwm, mc.pwm_offset)


        # If either motor exceeds pwm_max, slow the other to preserve the difference.
        if WHEEL_CONTROL_PLUS_CONFIG.flip_overflow:
            abs_pwm = [abs(raw[LEFT]), abs(raw[RIGHT])]
            if abs_pwm[LEFT] > pwm_max or abs_pwm[RIGHT] > pwm_max:
                if abs_pwm[LEFT] >= abs_pwm[RIGHT]:
                    overflow = abs_pwm[LEFT] - pwm_max
                    raw[LEFT] = pwm_max * (1 if raw[LEFT] > 0 else -1)
                    raw[RIGHT] -= overflow * (1 if raw[RIGHT] > 0 else -1)
                else:
                    overflow = abs_pwm[RIGHT] - pwm_max
                    raw[RIGHT] = pwm_max * (1 if raw[RIGHT] > 0 else -1)
                    raw[LEFT] -= overflow * (1 if raw[LEFT] > 0 else -1)

        for mtr in (LEFT, RIGHT):
            self.pwm_des[mtr] = sat(raw[mtr], pwm_max)
            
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
            if WHEEL_CONTROL_PLUS_CONFIG.motor_always_on:
                ka = WHEEL_CONTROL_PLUS_CONFIG.pwm_keepalive
                if abs(pwmL) < ka: pwmL = ka
                if abs(pwmR) < ka: pwmR = ka
            self.driver.pwm(pwmL, pwmR)
        except:
            self.logger.warn(f"Unable to command PWM of {self.pwm_des[LEFT]}, {self.pwm_des[RIGHT]} to the driver.")

        # Incorporate gyro readings.
        (self.omega, _) = self.gyro.read()
        self.phi += self.dt * self.omega

        # Detect stationary via filtered wheel vels (dwell-gated).
        vthr = WHEEL_CONTROL_PLUS_CONFIG.stationary.vel_thresh_rads
        below = (abs(self.vel[LEFT]) < vthr and abs(self.vel[RIGHT]) < vthr)
        if below:
            if self.stationary_since is None:
                self.stationary_since = now
            elapsed = (now - self.stationary_since).nanoseconds * 1e-9
            self.stationary = elapsed >= WHEEL_CONTROL_PLUS_CONFIG.stationary.hold_sec
        else:
            self.stationary_since = None
            self.stationary = False

        # Edge-triggered logs on stationary transitions.
        if self.stationary and not self.stationary_prev:
            self.offset_at_entry = self.gyro.offset
            if WHEEL_CONTROL_PLUS_CONFIG.stationary_gyro_offset_recal:
                self.logger.debug(
                    f"[stationary] recal ON "
                    f"(offset={self.gyro.offset:.5f} rad/s)"
                )
            else:
                self.logger.debug("[stationary], recal OFF")
        elif not self.stationary and self.stationary_prev:
            drift = self.gyro.offset - self.offset_at_entry
            self.logger.debug(
                f"[moving] released; offset drift during stop: "
                f"{drift:+.5f} rad/s (offset now {self.gyro.offset:.5f})"
            )
        self.stationary_prev = self.stationary

        # self.omega is already offset-subtracted in gyro.read()
        # When truly stationary, residual = offset error (EMA over runs)
        # offset_new = offset_old + alpha * (omegaraw - offset_old)
        # = (1 - alpha) * offset_old + alpha * omegaraw
        if WHEEL_CONTROL_PLUS_CONFIG.stationary_gyro_offset_recal and self.stationary:
            self.gyro.offset += WHEEL_CONTROL_PLUS_CONFIG.gyro_offset_alpha * self.omega
            self.logger.debug(f"gyro.offset: {self.gyro.offset}")

        # Publish /stationary.
        stat = Bool()
        stat.data = self.stationary
        self.pubstat.publish(stat)

        # Publish the actual and desired wheel states.  The number
        # position/velocity/efforts elements should either match the
        # number of names or be zero.
        self.pubcount = (self.pubcount + 1) % WHEEL_CONTROL_PLUS_CONFIG.publish_cycle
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
