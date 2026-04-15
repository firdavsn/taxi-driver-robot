#!/usr/bin/env python3
"""
encoder.py

Provides the Encoder class for reading quadrature wheel encoders via pigpio
GPIO edge callbacks.

Each motor has two Hall-effect channels (A and B) connected to GPIO pins.
The class registers rising- and falling-edge callbacks on all four channels
(two per motor). On each edge, the state of the other channel determines
whether the count increments or decrements, implementing standard quadrature
decoding (16 counts per motor shaft revolution, 780 per wheel revolution).

Stand-alone usage (no ROS):
  python3 encoder.py    # prints left/right tick counts at 20 Hz until Ctrl+C
"""

import pigpio
import time
import traceback
import os


# GPIO pin assignments for encoder channels A and B on each motor.
ENC_CHA_LEFT  = 23
ENC_CHB_LEFT  = 22
ENC_CHA_RIGHT = 24
ENC_CHB_RIGHT = 25

class Encoder:
    """Quadrature encoder reader for left and right drive motors."""

    def __init__(self,
                 chLA = ENC_CHA_LEFT,  chLB = ENC_CHB_LEFT,
                 chRA = ENC_CHA_RIGHT, chRB = ENC_CHB_RIGHT):
        """
        Connect to pigpio, configure GPIO inputs, and register edge callbacks.

        Sets all four channels as inputs with pull-up resistors (the Hall-effect
        chips are open-drain). Reads initial channel states, initializes tick
        counts to zero, then registers 8 callbacks (rising + falling for each
        of the 4 channels).
        """
        self.io = pigpio.pi()
        if not self.io.connected:
            raise Exception("Unable to connection to pigpio daemon!")
        print("Connected to pigpio daemon.")

        # Hall-effect chips are open-drain; pull-up resistors are required.
        for channel in [chLA, chLB, chRA, chRB]:
            print("Setting up input GPIO%2d with pull-up..." % channel)
            self.io.set_mode(channel, pigpio.INPUT)
            self.io.set_pull_up_down(channel, pigpio.PUD_UP)

        # Initial channel states (used by the quadrature decode callbacks).
        self.LA = self.io.read(chLA)
        self.LB = self.io.read(chLB)
        self.RA = self.io.read(chRA)
        self.RB = self.io.read(chRB)

        self.lcount = 0
        self.rcount = 0

        print("Starting the callback functions...")
        self.cbs = [self.io.callback(chLA, pigpio.RISING_EDGE,  self.LArise),
                    self.io.callback(chLB, pigpio.RISING_EDGE,  self.LBrise),
                    self.io.callback(chRA, pigpio.RISING_EDGE,  self.RArise),
                    self.io.callback(chRB, pigpio.RISING_EDGE,  self.RBrise),
                    self.io.callback(chLA, pigpio.FALLING_EDGE, self.LAfall),
                    self.io.callback(chLB, pigpio.FALLING_EDGE, self.LBfall),
                    self.io.callback(chRA, pigpio.FALLING_EDGE, self.RAfall),
                    self.io.callback(chRB, pigpio.FALLING_EDGE, self.RBfall)]

        print("Encoders reading.")

        self.start_time = time.time()
        # self.save_file_path = f'/home/robot/robotws/data/encoder/{int(time.time())}.csv'
        # os.makedirs(os.path.dirname(self.save_file_path), exist_ok=True)
        # with open(self.save_file_path, 'w') as f:
        #     f.write("caller,timestamp,LA,LB,RA,RB,lcount,rcount\n")

    def shutdown(self):
        """Cancel all callbacks, wait for completion, then stop pigpio."""
        print("Cancelling the encoder callback functions...")
        for cb in self.cbs:
            cb.cancel()
        time.sleep(0.25)

        print("Stopping the GPIO connection...")
        self.io.stop()

    def left(self):
        """Return the current left-wheel tick count (signed, unbounded integer)."""
        return (self.lcount)

    def right(self):
        """Return the current right-wheel tick count (signed, unbounded integer)."""
        return (self.rcount)

    # def save(self, caller=str):
    #     """Append a timestamped encoder state row to the log CSV for debugging."""
    #     with open(self.save_file_path, 'a') as f:
    #         t = time.time() - self.start_time
    #         f.write(f'{caller}, {t}, {self.LA}, {self.LB}, {self.RA}, {self.RB}, {self.lcount}, {self.rcount}\n')

    # Quadrature decode callbacks.
    #
    # State cycle for forward motion:
    #   (A=0, B=0) -> (A=1, B=0) -> (A=1, B=1) -> (A=0, B=1)
    #
    # On each edge, the *other* channel's current state determines direction:
    # increment if the transition matches the forward cycle, decrement otherwise.
    def LArise(self, gpio, level, tick):
        if (not self.LB):
            self.lcount += 1
        else:
            self.lcount -= 1
        self.LA = True
        # self.save("LArise")

    def LAfall(self, gpio, level, tick):
        if (self.LB):
            self.lcount += 1
        else:
            self.lcount -= 1
        self.LA = False
        # self.save("LAfall")

    def LBrise(self, gpio, level, tick):
        if (self.LA):
            self.lcount += 1
        else:
            self.lcount -= 1
        self.LB = True
        # self.save("LBrise")

    def LBfall(self, gpio, level, tick):
        if (not self.LA):
            self.lcount += 1
        else:
            self.lcount -= 1
        self.LB = False
        # self.save("LBfall")

    def RArise(self, gpio, level, tick):
        if (not self.RB):
            self.rcount += 1
        else:
            self.rcount -= 1
        self.RA = True
        # self.save("RArise")

    def RAfall(self, gpio, level, tick):
        if (self.RB):
            self.rcount += 1
        else:
            self.rcount -= 1
        self.RA = False
        # self.save("RAfall")

    def RBrise(self, gpio, level, tick):
        if (self.RA):
            self.rcount += 1
        else:
            self.rcount -= 1
        self.RB = True
        # self.save("RBrise")

    def RBfall(self, gpio, level, tick):
        if (not self.RA):
            self.rcount += 1
        else:
            self.rcount -= 1
        self.RB = False
        # self.save("RBfall")

"""
(a) How many counts per motor shaft rotation (rotation of the magnet disk)?
- 16

(b) How many north poles are thus on the magnet disk?
- 4

(c) How many counts per wheel shaft rotation (motor output)?
- 780

(d) What is the gear reduction in each motor (hint: it is very likely NOT 48 as labeled)?
- 49 for both
"""

def main(args=None):
    # Initialize the encoder object.
    encoder = Encoder()

    # Loop and read.
    print("Running...")
    try:
        while True:
            print("Encoders:  Left %5d - Right %5d" %
                  (encoder.left(), encoder.right()))
            time.sleep(0.05)
    except BaseException as ex:
        print("Ending due to exception: %s" % repr(ex))
        traceback.print_exc()

    # Cleanup (shutting down the callbacks).
    encoder.shutdown()

if __name__ == "__main__":
    main()
