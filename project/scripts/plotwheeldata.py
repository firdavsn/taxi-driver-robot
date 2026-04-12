#!/usr/bin/env python3
#
#   plotwheeldata.py [bagfoldername] [--start T] [--end T]
#
#   Plot the wheel command, desired, and actual for left/right wheels.
#   Saves plot.png in the bag folder.
#
import argparse
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import glob
import os
import sys

from rosbag2_py import SequentialReader, StorageOptions, ConverterOptions
from rclpy.serialization import deserialize_message
from sensor_msgs.msg import JointState


def wheeldata(msgs, t0, jointname):
    if not msgs:
        return ([], [], [], [])

    try:
        index = msgs[0].name.index(jointname)
    except (ValueError, IndexError):
        print(f"Warning: Joint '{jointname}' not found in messages.")
        return ([], [], [], [])

    t = np.array([(m.header.stamp.sec + m.header.stamp.nanosec * 1e-9) for m in msgs]) - t0

    pos = np.array([m.position[index] if len(m.position) > index else np.nan for m in msgs])
    vel = np.array([m.velocity[index] if len(m.velocity) > index else np.nan for m in msgs])
    eff = np.array([m.effort[index]   if len(m.effort)   > index else np.nan for m in msgs])

    return (t, pos, vel, eff)


def filter_by_time(t, arrays, t_start, t_end):
    """Filter time array and associated arrays to [t_start, t_end]."""
    if len(t) == 0:
        return [t] + list(arrays)
    mask = np.ones(len(t), dtype=bool)
    if t_start is not None:
        mask &= t >= t_start
    if t_end is not None:
        mask &= t <= t_end
    return [t[mask]] + [a[mask] for a in arrays]


def plotwheel(commandmsgs, desiredmsgs, statemsgs, t0, bagname, jointname, t_start, t_end):
    (tc, pc, vc, ec) = wheeldata(commandmsgs, t0, jointname)
    (td, pd, vd, ed) = wheeldata(desiredmsgs, t0, jointname)
    (ta, pa, va, ea) = wheeldata(statemsgs,   t0, jointname)

    if len(ta) == 0:
        print(f"Skipping plot for '{jointname}': No actual data found.")
        return

    # Apply time filtering
    tc, pc, vc, ec = filter_by_time(tc, (pc, vc, ec), t_start, t_end)
    td, pd, vd, ed = filter_by_time(td, (pd, vd, ed), t_start, t_end)
    ta, pa, va, ea = filter_by_time(ta, (pa, va, ea), t_start, t_end)

    if len(ta) == 0:
        print(f"Skipping plot for '{jointname}': No data in time range.")
        return

    # Compute velocity statistics over active (non-zero) regions
    vel_threshold = 0.01
    active_mask = np.abs(va) > vel_threshold

    # Noise: deviation of actual velocity from its moving average
    window = min(17, max(3, len(va) // 10))  # adaptive window, odd
    if window % 2 == 0:
        window += 1
    kernel = np.ones(window) / window
    if len(va) >= window:
        va_smooth = np.convolve(va, kernel, mode='same')
        noise = va - va_smooth
        noise_active = noise[active_mask]
        noise_mean = np.mean(np.abs(noise_active)) if len(noise_active) > 0 else np.nan
        noise_std = np.std(noise_active) if len(noise_active) > 0 else np.nan
    else:
        noise_mean, noise_std = np.nan, np.nan

    # Average error between desired and actual velocity
    if len(td) > 0 and len(ta) > 0:
        vd_interp = np.interp(ta, td, vd)
        err = np.abs(vd_interp - va)
        err_active = err[active_mask]
        avg_err = np.mean(err_active) if len(err_active) > 0 else np.nan
    else:
        avg_err = np.nan

    fig, axs = plt.subplots(nrows=3, sharex=True, figsize=(10, 8))

    def plot_set(ax, t, data, label, color, style, marker):
        if len(t) > 0:
            ax.plot(t, data, color=color, linestyle=style, marker=marker,
                    markersize=2, label=label, alpha=0.8)

    # Position
    plot_set(axs[0], tc, pc, 'Command', 'b', '--', 'o')
    plot_set(axs[0], td, pd, 'Desired', 'r', ':', 'o')
    plot_set(axs[0], ta, pa, 'Actual',  'g', '-', 'x')
    axs[0].set_ylabel('Position (rad)')
    axs[0].legend(loc='upper right', fontsize='small')

    # Velocity
    plot_set(axs[1], tc, vc, 'Command', 'b', '--', 'o')

    des_label = 'Desired'
    if not np.isnan(avg_err):
        des_label += f'  |  avg err: {avg_err:.3f} rad/s'
    plot_set(axs[1], td, vd, des_label, 'r', ':', 'o')

    act_label = 'Actual (Measured)'
    if not np.isnan(noise_mean):
        act_label += f'  |  noise: \u03bc={noise_mean:.3f}, \u03c3={noise_std:.3f}'
    plot_set(axs[1], ta, va, act_label, 'g', '-', 'x')

    axs[1].set_ylabel('Velocity (rad/sec)')
    axs[1].legend(loc='upper right', fontsize='small')

    # Effort/PWM
    plot_set(axs[2], tc, ec, 'Command', 'b', '--', 'o')
    plot_set(axs[2], td, ed, 'Desired', 'r', ':', 'o')
    plot_set(axs[2], ta, ea, 'Actual',  'g', '-', 'x')
    axs[2].set_ylabel('PWM (level)')
    axs[2].set_xlabel('Time (sec)')

    # Formatting
    time_range = ''
    if t_start is not None or t_end is not None:
        time_range = f' [{t_start or 0:.1f}s - {t_end or "end"}s]'
    axs[0].set_title(f"Joint: {jointname} | Bag: {bagname}{time_range}")

    for ax in axs:
        ax.grid(True, which='both', linestyle='--', alpha=0.5)
        ax.label_outer()

    fig.tight_layout()


def find_bag(bagname):
    """Resolve 'latest' or validate the given bag path."""
    if bagname == 'latest':
        print("Looking for latest ROS bag...")
        bag_files = glob.glob('*/*.mcap') + glob.glob('*/*.db3')
        if not bag_files:
            print("Error: Unable to find any .mcap or .db3 files in subdirectories.")
            return None
        latest_bag = max(bag_files, key=os.path.getmtime)
        return os.path.dirname(latest_bag)
    return bagname


def read_bag(bagname):
    """Open and read all relevant messages from a bag."""
    storage_id = 'sqlite3'
    if glob.glob(os.path.join(bagname, '*.mcap')):
        storage_id = 'mcap'

    reader = SequentialReader()
    try:
        storage_options = StorageOptions(uri=bagname, storage_id=storage_id)
        converter_options = ConverterOptions(input_serialization_format='cdr',
                                             output_serialization_format='cdr')
        reader.open(storage_options, converter_options)
    except Exception as e:
        print(f"Error: Could not open bag '{bagname}' with storage_id '{storage_id}'.")
        print(f"Details: {e}")
        return None, None, None, None, None

    metadata = reader.get_metadata()
    t0 = metadata.starting_time.nanoseconds * 1e-9

    print(f"Opened '{bagname}' with storage id: {storage_id}")
    print("Topics found in bag:")
    for x in reader.get_all_topics_and_types():
        print(f"  - {x.name} [{x.type}]")

    commandmsgs, desiredmsgs, statemsgs = [], [], []
    while reader.has_next():
        topic, rawdata, _ = reader.read_next()
        if topic == '/wheel_command':
            commandmsgs.append(deserialize_message(rawdata, JointState))
        elif topic == '/wheel_desired':
            desiredmsgs.append(deserialize_message(rawdata, JointState))
        elif topic == '/wheel_state':
            statemsgs.append(deserialize_message(rawdata, JointState))

    return commandmsgs, desiredmsgs, statemsgs, t0, bagname


def main():
    parser = argparse.ArgumentParser(
        description='Plot wheel command/desired/actual data from a ROS2 bag.')
    parser.add_argument('bag', nargs='?', default='latest',
                        help='Bag folder path (default: latest)')
    parser.add_argument('--start', type=float, default=None,
                        help='Start time in seconds (relative to bag start)')
    parser.add_argument('--end', type=float, default=None,
                        help='End time in seconds (relative to bag start)')
    args = parser.parse_args()

    bagname = find_bag(args.bag)
    if bagname is None:
        return

    result = read_bag(bagname)
    if result[0] is None:
        return
    commandmsgs, desiredmsgs, statemsgs, t0, bagname = result

    if not (commandmsgs or desiredmsgs or statemsgs):
        print("No relevant wheel messages found in the bag.")
        return

    plotwheel(commandmsgs, desiredmsgs, statemsgs, t0, bagname, 'leftwheel',  args.start, args.end)
    plotwheel(commandmsgs, desiredmsgs, statemsgs, t0, bagname, 'rightwheel', args.start, args.end)

    # Save to bag directory
    # savefig saves all open figures only if using a single figure; use plt to save all
    # Since we have 2 figures (left + right), save them combined or separately
    bagname_base = os.path.basename(bagname)
    figs = [plt.figure(n) for n in plt.get_fignums()]
    if len(figs) == 1:
        figs[0].savefig(os.path.join(bagname, f'{bagname_base}-plot.png'), dpi=150)
    elif len(figs) >= 2:
        # Save each wheel as separate file, and a combined one
        for i, (fig, name) in enumerate(zip(figs, ['leftwheel', 'rightwheel'])):
            fig.savefig(os.path.join(bagname, f'{bagname_base}-plot_{name}.png'), dpi=150)
        # Also save a combined figure with both

    print(f"\nPlot(s) saved to {bagname}/")
    plt.show()


if __name__ == "__main__":
    main()
