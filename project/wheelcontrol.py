#!/usr/bin/env python3
#
#   wheelcontrol.py
#
#
#   Node:       /wheelcontrol
#   Publish:    /wheel_state            sensor_msgs/JointState
#               /wheel_desired          sensor_msgs/JointState
#   Subscribe:  /wheel_command          sensor_msgs/JointState
#
#   Other Inputs:   Encoder Channels (GPIO)
#   Other Outputs:  Motor Driver Commands (via I2C)
#
#  This node implements the wheel control loop.  It subscribes to
#  velocity commands, applies feedback from the encoders, and sends
#  commands to the motor driver.  It also publishes the actual and
#  desired wheel states for monitoring.
#
import rclpy
import smbus
import traceback

from math import pi
import numpy as np

from project.encoder import Encoder
from project.driver  import Driver

from rclpy.node         import Node
from sensor_msgs.msg    import JointState

from project.config import (
    T_FBK, T_FILTER, V_MAX, PWM_MAX, A_MAX, ERROR_MAX,
    PWM_PER_RADS_LEFT, PWM_PER_RADS_RIGHT, PWM_OFFSET_LEFT, PWM_OFFSET_RIGHT,
    FILTER_VEL, APPLY_FEEDBACK, FLIP_OVERFLOW,
    SERVORATE, PUBLISHRATE, PUBLISHCYCLE, EXPECTED_COMMAND_RATE
)


#
#   Constants
#
# Left/right definitions
LEFT   = 0
RIGHT  = 1
MOTORS = 2

LEFTNAME  = 'leftwheel'
RIGHTNAME = 'rightwheel'
MOTORNUM  = {LEFTNAME:LEFT, RIGHTNAME:RIGHT}
assert MOTORS == len(MOTORNUM)

COUNTS_PER_REV = 16     # magnetic disk (not wheel)
L_GEAR_RATIO   = 49.0   # gear ratio of the motor -- small disk : wheel
R_GEAR_RATIO   = 49.0



#
#   Utilities
#
def sat(x, limit):
    # Saturate the value to +/- the limit.
    return min(max(x, -limit), limit)

def inflate(x, offset):
    # Add the offset in each direction, leaving just a tiny deadband.
    if   (x >  1.0): return (x + offset)
    elif (x < -1.0): return (x - offset)
    else:            return (x)


#
#   Wheel Control Node Class
#
class WheelControlNode(Node):
    # Initialization.
    def __init__(self, name):
        # Initialize the node, naming it as specified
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

        # Create the publishers for the actual and (internal) desired velocities.
        self.pubdes = self.create_publisher(JointState, 'wheel_desired', 10)
        self.pubact = self.create_publisher(JointState, 'wheel_state',   10)

        # Create a subscriber to listen to wheel commands (velocity).
        self.subcmd = self.create_subscription(
            JointState, 'wheel_command', self.cb_cmdmsg, 10)

        # Create the timer to drive the node.
        self.lastnow = self.get_clock().now()
        self.timer   = self.create_timer(1/SERVORATE, self.cb_timer)
        rate         = 1e9 / self.timer.timer_period_ns
        self.dt      = None

        # Report and return.
        self.get_logger().info("Wheel control running at %fHz" % rate)

    # Shutdown
    def shutdown(self):
        # Destroy the timer.
        self.timer.destroy()

        # Clean up the low level.
        self.driver.shutdown()
        self.encoder.shutdown()

        # Finally, shut down the node.
        self.destroy_node()

    # Command subscription callback
    def cb_cmdmsg(self, msg):
        # Check the message structure.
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
            
        # self.get_logger().info("Received command: %s" % str(msg))
        
    # Helpers
    def _calc_mtr_pos(self, mtr: int) -> float:
        count = self.encoder.left() if mtr == LEFT else self.encoder.right()
        gear_ratio = L_GEAR_RATIO if mtr == LEFT else R_GEAR_RATIO
        return count * (2 * pi / (COUNTS_PER_REV * gear_ratio))

    def _calc_mtr_vel(self, mtr: int) -> float:
        pos = self.pos[mtr]
        pos_prev = self.pos_prev[mtr]
        vel = (pos - pos_prev) / self.dt
        if FILTER_VEL:
            vel_prev = self.vel_prev[mtr]
            vel = vel_prev + self.dt / T_FILTER * (vel - vel_prev)  # low-pass filter velocity
        return vel

    def update_pos(self):
        for mtr in (LEFT, RIGHT):
            self.pos_prev[mtr] = self.pos[mtr]
            self.pos[mtr] = self._calc_mtr_pos(mtr)

    def update_vel(self):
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
            
            # Calculate feedback velocity from position error, and add to command velocity
            # if APPLY_FEEDBACK:
            #     error = self.pos_des[mtr] - self.pos[mtr]
            #     v_fbk = error / T_FBK 
            # else: 
            #     v_fbk = 0
            # v_des = self.cmdvel[mtr] + v_fbk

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
        """
        v_fbk = [0.0, 0.0]
        if APPLY_FEEDBACK:
            for mtr in (LEFT, RIGHT):
                error = self.pos_des[mtr] - self.pos[mtr]
                error = sat(error, ERROR_MAX)  # limit the error to prevent extreme feedback
                v_fbk[mtr] = error / T_FBK
        return v_fbk
    
    def update_pwm_des(self, vel):
        # Compute raw PWM for both motors based on velocity argument.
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
            

    # Timer callback
    def cb_timer(self):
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
            self.driver.pwm(self.pwm_des[LEFT], self.pwm_des[RIGHT])
        except:
            self.get_logger().warn(f"Unable to command PWM of {self.pwm_des[LEFT]}, {self.pwm_des[RIGHT]} to the driver.")

        # Publish the actual and desired wheel states.  The number
        # position/velocity/efforts elements should either match the
        # number of names or be zero.
        self.pubcount = (self.pubcount + 1) % PUBLISHCYCLE
        if not self.pubcount:
            msg = JointState()
            msg.header.stamp = now.to_msg()

            msg.name         = [LEFTNAME,       RIGHTNAME]
            msg.position     = [self.pos[LEFT], self.pos[RIGHT]]
            msg.velocity     = [self.vel[LEFT], self.vel[RIGHT]]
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
