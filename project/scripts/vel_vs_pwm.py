#!/usr/bin/env python3
#
#   vel_vs_pwm.py
#
#   Automated data collection and plotting for wheel velocity vs PWM.
#   Creates two graphs: forward motion and spinning motion.
#
#   Usage:  python3 vel_vs_pwm.py               (collect data + plot)
#           python3 vel_vs_pwm.py --plot-only   (plot from existing bags)
#
import os
import sys
import time
import signal
import shutil
import subprocess
import threading
import traceback
import csv # Added for CSV export

import smbus
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState
from rosbag2_py import SequentialReader, StorageOptions, ConverterOptions
from rclpy.serialization import deserialize_message

from math import pi
from src.project.project.lowlevel.encoder import Encoder
from src.project.project.lowlevel.driver  import Driver


PWM_LEVELS   = [0, 30, 50, 60, 70, 100, 150, 200]   # negatives auto-generated
HOLD_TIME    = 3.0      # Seconds to hold each PWM level
SETTLE_TIME  = 1.0      # Seconds to discard at start of each level (transient)
PUBLISH_RATE = 50.0     # Hz for state/pwm publishing
VEL_THRESH   = 0.2      # rad/s - points with |vel| below this are considered deadzone

DATA_DIR     = os.path.expanduser('~/robotws/data/vel_vs_pwm')
FORWARD_BAG  = os.path.join(DATA_DIR, 'forward')
SPIN_BAG     = os.path.join(DATA_DIR, 'spin')

# Encoder/motor constants (from wheelcontrol.py)
COUNTS_PER_REV = 16
L_GEAR_RATIO   = 49.0
R_GEAR_RATIO   = 49.0


# PWM Test Node - reads encoders, publishes state, drives motors
class PWMTestNode(Node):
    def __init__(self, name, encoder, driver):
        super().__init__(name)
        self.encoder = encoder
        self.driver  = driver

        self.current_pwmL = 0
        self.current_pwmR = 0

        self.prev_posL = 0.0
        self.prev_posR = 0.0
        self.velL = 0.0
        self.velR = 0.0
        self.prev_time = None

        self.pub_state = self.create_publisher(JointState, '/wheel_state', 10)
        self.pub_pwm   = self.create_publisher(JointState, '/pwm_test',   10)

        self.timer = self.create_timer(1.0 / PUBLISH_RATE, self.cb_timer)

    def set_pwm(self, pwmL, pwmR):
        self.current_pwmL = int(pwmL)
        self.current_pwmR = int(pwmR)
        self.driver.pwm(self.current_pwmL, self.current_pwmR)

    def cb_timer(self):
        now = self.get_clock().now()
        stamp = now.to_msg()

        # Get encoder positions
        countL = self.encoder.left()
        countR = self.encoder.right()
        posL = countL * (2.0 * pi / (COUNTS_PER_REV * L_GEAR_RATIO))
        posR = countR * (2.0 * pi / (COUNTS_PER_REV * R_GEAR_RATIO))

        # Compute velocity (dp/dt)
        if self.prev_time is not None:
            dt = (now - self.prev_time).nanoseconds * 1e-9
            if dt > 0:
                self.velL = (posL - self.prev_posL) / dt
                self.velR = (posR - self.prev_posR) / dt
        self.prev_posL = posL
        self.prev_posR = posR
        self.prev_time = now

        # Publish /wheel_state
        state_msg = JointState()
        state_msg.header.stamp = stamp
        state_msg.name     = ['leftwheel', 'rightwheel']
        state_msg.position = [posL, posR]
        state_msg.velocity = [self.velL, self.velR]
        state_msg.effort   = []
        self.pub_state.publish(state_msg)

        # Publish /pwm_test
        pwm_msg = JointState()
        pwm_msg.header.stamp = stamp
        pwm_msg.name     = ['leftwheel', 'rightwheel']
        pwm_msg.position = []
        pwm_msg.velocity = []
        pwm_msg.effort   = [float(self.current_pwmL), float(self.current_pwmR)]
        self.pub_pwm.publish(pwm_msg)


# Build the PWM test sequence for a given mode
def build_pwm_sequence(mode):
    """Returns list of (pwmL, pwmR) tuples."""
    sequence = []
    # Positive levels
    for pwm in PWM_LEVELS:
        if mode == 'forward':
            sequence.append((pwm, pwm))
        else:  # spin
            sequence.append((pwm, -pwm))
    # Negative levels (skip 0 to avoid duplicate)
    for pwm in PWM_LEVELS:
        if pwm == 0:
            continue
        if mode == 'forward':
            sequence.append((-pwm, -pwm))
        else:  # spin
            sequence.append((-pwm, pwm))
    # End with zero
    sequence.append((0, 0))
    return sequence


# Collect data for one mode (forward or spin)
def collect_data(mode, bag_dir, node):
    # Clean output directory
    if os.path.exists(bag_dir):
        shutil.rmtree(bag_dir)
    os.makedirs(os.path.dirname(bag_dir), exist_ok=True)

    # Start bag recording
    bag_proc = subprocess.Popen(
        ['ros2', 'bag', 'record', '/wheel_state', '/pwm_test', '-o', bag_dir],
        preexec_fn=os.setsid
    )
    time.sleep(2.0)  # Wait for bag recorder to initialize

    sequence = build_pwm_sequence(mode)
    print(f"\n=== Starting {mode} mode ({len(sequence)} steps, ~{len(sequence)*HOLD_TIME:.0f}s) ===")

    try:
        for i, (pwmL, pwmR) in enumerate(sequence):
            print(f"  [{i+1}/{len(sequence)}] PWM: L={pwmL:+4d}, R={pwmR:+4d}")
            node.set_pwm(pwmL, pwmR)
            time.sleep(HOLD_TIME)
    finally:
        # Always stop motors and bag
        node.set_pwm(0, 0)
        time.sleep(0.5)
        os.killpg(os.getpgid(bag_proc.pid), signal.SIGINT)
        bag_proc.wait(timeout=10)

    print(f"=== {mode} mode complete, bag saved to {bag_dir} ===")


# Read a ROS2 bag and extract messages
def read_bag(bag_dir):
    reader = SequentialReader()
    storage_options  = StorageOptions(uri=bag_dir, storage_id='mcap')
    converter_options = ConverterOptions(
        input_serialization_format='cdr',
        output_serialization_format='cdr')
    reader.open(storage_options, converter_options)

    state_msgs = []
    pwm_msgs   = []
    while reader.has_next():
        topic, rawdata, _ = reader.read_next()
        if topic == '/wheel_state':
            state_msgs.append(deserialize_message(rawdata, JointState))
        elif topic == '/pwm_test':
            pwm_msgs.append(deserialize_message(rawdata, JointState))

    print(f". Read {len(state_msgs)} state msgs, {len(pwm_msgs)} pwm msgs from {bag_dir}")
    return state_msgs, pwm_msgs


# Extract average velocity for each PWM level from bag data
def extract_vel_vs_pwm(state_msgs, pwm_msgs):
    """Returns dict: {(pwmL, pwmR): (mean_velL, mean_velR)}"""
    if not pwm_msgs or not state_msgs:
        return {}

    def msg_time(m):
        return m.header.stamp.sec + m.header.stamp.nanosec * 1e-9

    # Build PWM timeline: detect segments of constant PWM
    segments = []  # list of (pwmL, pwmR, start_time, end_time)
    cur_pwmL = pwm_msgs[0].effort[0]
    cur_pwmR = pwm_msgs[0].effort[1]
    seg_start = msg_time(pwm_msgs[0])

    for m in pwm_msgs[1:]:
        pL = m.effort[0]
        pR = m.effort[1]
        t  = msg_time(m)
        if pL != cur_pwmL or pR != cur_pwmR:
            segments.append((cur_pwmL, cur_pwmR, seg_start, t))
            cur_pwmL = pL
            cur_pwmR = pR
            seg_start = t
    # Final segment
    segments.append((cur_pwmL, cur_pwmR, seg_start, msg_time(pwm_msgs[-1]) + 1.0))

    # Build velocity timeline
    vel_data = []  # list of (time, velL, velR)
    for m in state_msgs:
        t = msg_time(m)
        velL = m.velocity[0] if len(m.velocity) > 0 else 0.0
        velR = m.velocity[1] if len(m.velocity) > 1 else 0.0
        vel_data.append((t, velL, velR))
    vel_data = np.array(vel_data)

    # For each segment, compute average velocity (after settle time)
    results = {}
    for (pL, pR, t_start, t_end) in segments:
        t_settled = t_start + SETTLE_TIME
        if t_settled >= t_end:
            continue  # Segment too short
        mask = (vel_data[:, 0] >= t_settled) & (vel_data[:, 0] < t_end)
        if not np.any(mask):
            continue
        mean_velL = np.mean(vel_data[mask, 1])
        mean_velR = np.mean(vel_data[mask, 2])
        results[(int(pL), int(pR))] = (mean_velL, mean_velR)

    return results


# Fit a line to non-deadzone points on one side (positive or negative PWM).
# Returns (slope, intercept, x_intercept) or None if not enough points.
def fit_half(x, vel):
    x = np.array(x, dtype=float)
    vel = np.array(vel, dtype=float)
    mask = np.abs(vel) > VEL_THRESH
    if np.sum(mask) < 2:
        return None
    coeffs = np.polyfit(x[mask], vel[mask], 1)  # slope, intercept
    slope, intercept = coeffs
    x_intercept = -intercept / slope if abs(slope) > 1e-9 else float('nan')
    return slope, intercept, x_intercept


# Plot one wheel's best-fit lines (pos and neg halves) on an axis.
# ann_idx tracks the next annotation line index (shared across calls per axis).
def plot_fit(ax, x, vel, color, label_prefix, ann_idx):
    x = np.array(x, dtype=float)
    vel = np.array(vel, dtype=float)

    # Split into positive and negative PWM halves
    pos_mask = x > 0
    neg_mask = x < 0

    for half_name, mask in [('pos', pos_mask), ('neg', neg_mask)]:
        fit = fit_half(x[mask], vel[mask])
        if fit is None:
            continue
        slope, intercept, x_int = fit
        # Draw fit line spanning the half's PWM range
        x_fit = np.linspace(x[mask].min(), x[mask].max(), 100)
        y_fit = slope * x_fit + intercept
        ax.plot(x_fit, y_fit, color=color, linestyle='--', linewidth=1.5, alpha=0.7)

        sign = '+' if half_name == 'pos' else '-'
        text = f"{label_prefix} ({sign}PWM): slope={slope:.4f}, deadzone={x_int:+.1f}"
        ax.text(0.02, 0.98 - ann_idx[0] * 0.06, text,
                transform=ax.transAxes, fontsize=8, verticalalignment='top',
                color=color)
        ann_idx[0] += 1


# Plot results
def plot_results(forward_data, spin_data):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    # Forward plot
    if forward_data:
        pwm_vals = sorted(forward_data.keys(), key=lambda k: k[0])
        x    = [k[0] for k in pwm_vals]
        velL = [forward_data[k][0] for k in pwm_vals]
        velR = [forward_data[k][1] for k in pwm_vals]
        ax1.scatter(x, velL, c='blue',  marker='o', s=40, zorder=3, label='Left wheel')
        ax1.scatter(x, velR, c='red',   marker='s', s=40, zorder=3, label='Right wheel')
        ann = [0]
        plot_fit(ax1, x, velL, 'blue', 'L', ann)
        plot_fit(ax1, x, velR, 'red',  'R', ann)
    ax1.set_xlabel('PWM Command')
    ax1.set_ylabel('Wheel Velocity (rad/s)')
    ax1.set_title('Forward Motion: Velocity vs PWM')
    ax1.legend(loc='lower right')
    ax1.grid(True, linestyle='--', alpha=0.5)
    ax1.axhline(y=0, color='k', linewidth=0.5)
    ax1.axvline(x=0, color='k', linewidth=0.5)

    # Spin plot
    if spin_data:
        pwm_vals = sorted(spin_data.keys(), key=lambda k: k[0])
        x    = [k[0] for k in pwm_vals]
        velL = [spin_data[k][0] for k in pwm_vals]
        velR = [spin_data[k][1] for k in pwm_vals]
        ax2.scatter(x, velL, c='blue',  marker='o', s=40, zorder=3, label='Left wheel')
        ax2.scatter(x, velR, c='red',   marker='s', s=40, zorder=3, label='Right wheel')
        ann = [0]
        plot_fit(ax2, x, velL, 'blue', 'L', ann)
        plot_fit(ax2, x, velR, 'red',  'R', ann)
    ax2.set_xlabel('PWM Command (left wheel)')
    ax2.set_ylabel('Wheel Velocity (rad/s)')
    ax2.set_title('Spin Motion: Velocity vs PWM')
    ax2.legend(loc='lower right')
    ax2.grid(True, linestyle='--', alpha=0.5)
    ax2.axhline(y=0, color='k', linewidth=0.5)
    ax2.axvline(x=0, color='k', linewidth=0.5)

    fig.tight_layout()
    plot_path = os.path.join(DATA_DIR, 'vel_vs_pwm.png')
    fig.savefig(plot_path, dpi=150)
    print(f"\nPlot saved to {plot_path}")
    plt.show()


def main():
    plot_only = '--plot-only' in sys.argv

    if not plot_only:
        # Initialize hardware
        i2cbus  = smbus.SMBus(1)
        driver  = Driver(i2cbus)
        encoder = Encoder()

        # Initialize ROS and create node
        rclpy.init()
        node = PWMTestNode('pwm_test_node', encoder, driver)

        # Spin node in background thread
        spin_thread = threading.Thread(target=rclpy.spin, args=(node,), daemon=True)
        spin_thread.start()

        try:
            collect_data('forward', FORWARD_BAG, node)
            collect_data('spin',    SPIN_BAG,    node)
        except BaseException as ex:
            print(f"Exception during data collection: {repr(ex)}")
            traceback.print_exc()
        finally:
            node.set_pwm(0, 0)
            driver.shutdown()
            encoder.shutdown()
            rclpy.shutdown()

    # Read bags and plot
    print("\nProcessing bags...")
    forward_state, forward_pwm = read_bag(FORWARD_BAG)
    spin_state, spin_pwm       = read_bag(SPIN_BAG)

    forward_data = extract_vel_vs_pwm(forward_state, forward_pwm)
    spin_data    = extract_vel_vs_pwm(spin_state, spin_pwm)

    print(f"\nForward data points: {len(forward_data)}")
    for k in sorted(forward_data.keys(), key=lambda k: k[0]):
        vL, vR = forward_data[k]
        print(f"  PWM={k[0]:+4d}: velL={vL:+.3f} rad/s, velR={vR:+.3f} rad/s")

    print(f"\nSpin data points: {len(spin_data)}")
    for k in sorted(spin_data.keys(), key=lambda k: k[0]):
        vL, vR = spin_data[k]
        print(f"  PWM L={k[0]:+4d} R={k[1]:+4d}: velL={vL:+.3f} rad/s, velR={vR:+.3f} rad/s")

    # --- CSV EXPORT BLOCK ---
    csv_path = os.path.join(DATA_DIR, 'vel_vs_pwm_data.csv')
    try:
        with open(csv_path, mode='w', newline='') as csv_file:
            csv_writer = csv.writer(csv_file)
            # Write header
            csv_writer.writerow(['Mode', 'Left_Motor_PWM', 'Left_Motor_Vel', 'Right_Motor_PWM', 'Right_Motor_Vel'])
            
            # Write forward data
            for k in sorted(forward_data.keys(), key=lambda k: k[0]):
                csv_writer.writerow(['forward', k[0], forward_data[k][0], k[1], forward_data[k][1]])
                
            # Write spin data
            for k in sorted(spin_data.keys(), key=lambda k: k[0]):
                csv_writer.writerow(['spin', k[0], spin_data[k][0], k[1], spin_data[k][1]])
                
        print(f"\nCSV data successfully saved to {csv_path}")
    except Exception as e:
        print(f"\nError saving CSV data: {e}")
    # ------------------------

    plot_results(forward_data, spin_data)


if __name__ == "__main__":
    main()