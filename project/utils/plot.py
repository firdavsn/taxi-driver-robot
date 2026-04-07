#!/usr/bin/env python3

import argparse
import glob
import os

import matplotlib.pyplot as plt
import numpy as np


DATA_DIR = os.path.join(os.path.dirname(__file__), '..', '..', '..', '..', 'data', 'encoder')


def find_latest_csv():
    files = glob.glob(os.path.join(DATA_DIR, '*.csv'))
    if not files:
        raise FileNotFoundError(f'No CSV files found in {DATA_DIR}')
    return max(files, key=os.path.getmtime)


def parse_bool(val):
    v = val.strip().lower()
    if v in ('true', '1'):
        return 1
    return 0


def read_encoder_csv(csv_path):
    timestamps = []
    lcount = []
    rcount = []
    LA, LB, RA, RB = [], [], [], []

    with open(csv_path) as f:
        header = f.readline()  # skip header
        for line in f:
            parts = line.strip().split(',')
            if len(parts) < 8:
                continue
            timestamps.append(float(parts[1]))
            LA.append(parse_bool(parts[2]))
            LB.append(parse_bool(parts[3]))
            RA.append(parse_bool(parts[4]))
            RB.append(parse_bool(parts[5]))
            lcount.append(int(parts[6]))
            rcount.append(int(parts[7]))

    return (np.array(timestamps), np.array(LA), np.array(LB),
            np.array(RA), np.array(RB), np.array(lcount), np.array(rcount))


def plot_encoder(csv_path, start=None, end=None):
    timestamps, LA, LB, RA, RB, lcount, rcount = read_encoder_csv(csv_path)

    # Timestamps are (start_time - time.time()), so negate and zero-base.
    t = -(timestamps - timestamps[0])

    # Filter to [start, end] time range.
    mask = np.ones(len(t), dtype=bool)
    if start is not None:
        mask &= t >= start
    if end is not None:
        mask &= t <= end
    t, LA, LB, RA, RB, lcount, rcount = (
        a[mask] for a in (t, LA, LB, RA, RB, lcount, rcount)
    )

    fig, axes = plt.subplots(3, 1, sharex=True, figsize=(10, 8))

    # Subplot 1: encoder counts
    axes[0].plot(t, lcount, label='lcount (left)')
    axes[0].plot(t, rcount, label='rcount (right)')
    axes[0].set_ylabel('Encoder Counts')
    axes[0].legend()
    axes[0].grid(True)

    # Subplot 2: left wheel channels
    axes[1].step(t, LA, where='post', color='red', label='LA')
    axes[1].step(t, LB, where='post', color='blue', label='LB')
    axes[1].set_ylabel('Left Wheel')
    axes[1].legend(loc='upper right')
    axes[1].grid(True)

    # Subplot 3: right wheel channels
    axes[2].step(t, RA, where='post', color='red', label='RA')
    axes[2].step(t, RB, where='post', color='blue', label='RB')
    axes[2].set_ylabel('Right Wheel')
    axes[2].set_xlabel('Time (s)')
    axes[2].legend(loc='upper right')
    axes[2].grid(True)

    fig.suptitle(os.path.basename(csv_path))
    plt.tight_layout(rect=[0, 0, 1, 0.96])

    png_path = csv_path.rsplit('.', 1)[0] + '.png'
    fig.savefig(png_path)
    print(f'Saved: {png_path}')
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description='Plot encoder CSV data.')
    parser.add_argument('csv', nargs='?', default=None, help='Path to encoder CSV (default: latest)')
    parser.add_argument('--start', type=float, default=None, help='Start time in seconds')
    parser.add_argument('--end', type=float, default=None, help='End time in seconds')
    args = parser.parse_args()

    csv_path = args.csv
    if csv_path is None:
        csv_path = find_latest_csv()
        print(f'Using latest CSV: {csv_path}')

    if not os.path.isfile(csv_path):
        raise FileNotFoundError(f'CSV not found: {csv_path}')

    plot_encoder(csv_path, start=args.start, end=args.end)


if __name__ == '__main__':
    main()
