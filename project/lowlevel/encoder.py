#!/usr/bin/env python3
"""
encoder.py

Quadrature wheel encoder reader via pigpio edge cbs.
"""

import pigpio
import time
import traceback
import os

from project.config import ENCODER_CONFIG


class Encoder:
    """Quadrature encoder reader for L/R drive mtrs."""

    def __init__(self,
                 chLA = ENCODER_CONFIG.enc_cha_left,  chLB = ENCODER_CONFIG.enc_chb_left,
                 chRA = ENCODER_CONFIG.enc_cha_right, chRB = ENCODER_CONFIG.enc_chb_right):
        self.io = pigpio.pi()
        if not self.io.connected:
            raise Exception("Unable to connection to pigpio daemon!")
        print("Connected to pigpio daemon.")

        # Hall chips open-drain -- pull-ups required.
        for channel in [chLA, chLB, chRA, chRB]:
            print("Setting up input GPIO%2d with pull-up..." % channel)
            self.io.set_mode(channel, pigpio.INPUT)
            self.io.set_pull_up_down(channel, pigpio.PUD_UP)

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

    def shutdown(self):
        print("Cancelling the encoder callback functions...")
        for cb in self.cbs:
            cb.cancel()
        time.sleep(0.25)

        print("Stopping the GPIO connection...")
        self.io.stop()

    def left(self):
        return (self.lcount)

    def right(self):
        return (self.rcount)

    # ---- Quadrature cbs ----
    # Fwd cycle (A,B): 00 -> 10 -> 11 -> 01. On each edge, other channel's
    # state picks +1 (matches fwd) vs -1.
    def LArise(self, gpio, level, tick):
        if (not self.LB):
            self.lcount += 1
        else:
            self.lcount -= 1
        self.LA = True

    def LAfall(self, gpio, level, tick):
        if (self.LB):
            self.lcount += 1
        else:
            self.lcount -= 1
        self.LA = False

    def LBrise(self, gpio, level, tick):
        if (self.LA):
            self.lcount += 1
        else:
            self.lcount -= 1
        self.LB = True

    def LBfall(self, gpio, level, tick):
        if (not self.LA):
            self.lcount += 1
        else:
            self.lcount -= 1
        self.LB = False

    def RArise(self, gpio, level, tick):
        if (not self.RB):
            self.rcount += 1
        else:
            self.rcount -= 1
        self.RA = True

    def RAfall(self, gpio, level, tick):
        if (self.RB):
            self.rcount += 1
        else:
            self.rcount -= 1
        self.RA = False

    def RBrise(self, gpio, level, tick):
        if (self.RA):
            self.rcount += 1
        else:
            self.rcount -= 1
        self.RB = True

    def RBfall(self, gpio, level, tick):
        if (not self.RA):
            self.rcount += 1
        else:
            self.rcount -= 1
        self.RB = False

# Counts/mtr-rev = 16; N magnet poles = 4; counts/wheel-rev = 780; gear = 49:1.

def main(args=None):
    encoder = Encoder()

    print("Running...")
    try:
        while True:
            print("Encoders:  Left %5d - Right %5d" %
                  (encoder.left(), encoder.right()))
            time.sleep(0.05)
    except BaseException as ex:
        print("Ending due to exception: %s" % repr(ex))
        traceback.print_exc()

    encoder.shutdown()

if __name__ == "__main__":
    main()
