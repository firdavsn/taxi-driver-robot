#!/usr/bin/env python3
"""
encoder.py

The Encoder class reads from the quadrature encoders on the motors, 
counting the ticks and storing in count variables. These can be 
read by the other code to convert to motor positions.
"""

import pigpio
import time
import traceback
import os

# Define the constants.
ENC_CHA_LEFT  = 23              # Left/Right encoder channels A/B
ENC_CHB_LEFT  = 22              # These are the GPIO channels.
ENC_CHA_RIGHT = 24
ENC_CHB_RIGHT = 25

class Encoder:
    # Initialize.
    def __init__(self,
                 chLA = ENC_CHA_LEFT,  chLB = ENC_CHB_LEFT,
                 chRA = ENC_CHA_RIGHT, chRB = ENC_CHB_RIGHT):
        # Initialize the connection to the pigpio daemon.
        self.io = pigpio.pi()
        if not self.io.connected:
            raise Exception("Unable to connection to pigpio daemon!")
        print("Connected to pigpio daemon.")

        # Setup the input pins with a pull-up resistor.  The encoders
        # (Hall Effect chip) are open drain output, i.e. only pull
        # down.  Set up all channels this way:
        for channel in [chLA, chLB, chRA, chRB]:
            print("Setting up input GPIO%2d with pull-up..." % channel)
            self.io.set_mode(channel, pigpio.INPUT) 
            self.io.set_pull_up_down(channel, pigpio.PUD_UP) 

        # Prepare/initialize the channel states.
        self.LA = self.io.read(chLA)
        self.LB = self.io.read(chLB)
        self.RA = self.io.read(chRA)
        self.RB = self.io.read(chRB)

        # Prepare/initialize the encoder counts.
        self.lcount = 0
        self.rcount = 0

        # Finally, prepare the callbacks, setting things up.
        print("Starting the callback functions...")
        self.cbs = [self.io.callback(chLA, pigpio.RISING_EDGE,  self.LArise),
                    self.io.callback(chLB, pigpio.RISING_EDGE,  self.LBrise),
                    self.io.callback(chRA, pigpio.RISING_EDGE,  self.RArise),
                    self.io.callback(chRB, pigpio.RISING_EDGE,  self.RBrise),
                    self.io.callback(chLA, pigpio.FALLING_EDGE, self.LAfall),
                    self.io.callback(chLB, pigpio.FALLING_EDGE, self.LBfall),
                    self.io.callback(chRA, pigpio.FALLING_EDGE, self.RAfall),
                    self.io.callback(chRB, pigpio.FALLING_EDGE, self.RBfall)]

        # Report and return.
        print("Encoders reading.")
        
        self.start_time = time.time()
        # self.save_file_path = f'/home/robot/robotws/data/encoder/{int(time.time())}.csv'
        # os.makedirs(os.path.dirname(self.save_file_path), exist_ok=True)
        # with open(self.save_file_path, 'w') as f:
        #     f.write("caller,timestamp,LA,LB,RA,RB,lcount,rcount\n")
        

    # Cleanup.
    def shutdown(self):
        # Simply cancel the callback functions, waiting until all is done.
        print("Cancelling the encoder callback functions...")
        for cb in self.cbs:
            cb.cancel()
        time.sleep(0.25)

        # Finally stop the I/O.
        print("Stopping the GPIO connection...")
        self.io.stop()


    # Report
    def left(self):
        return (self.lcount)
    def right(self):
        return (self.rcount)

    def save(self, caller=str):
        return
        with open(self.save_file_path, 'a') as f:
            t = self.start_time - time.time()
            f.write(f'{caller}, {t}, {self.LA}, {self.LB}, {self.RA}, {self.RB}, {self.lcount}, {self.rcount}\n')
        
    ####### State Table ##########
    # A | B
    # 0 | 0
    # 1 | 0
    # 1 | 1
    # 0 | 1
    ##############################
    # Callback Functions:
    def LArise(self, gpio, level, tick):
        if (not self.LB):
            self.lcount += 1
        else:
            self.lcount -= 1
        self.LA = True
        self.save("LArise")

    def LAfall(self, gpio, level, tick):
        if (self.LB):
            self.lcount += 1
        else:
            self.lcount -= 1
        self.LA = False
        self.save("LAfall")

    def LBrise(self, gpio, level, tick):
        if (self.LA):
            self.lcount += 1
        else:
            self.lcount -= 1
        self.LB = True
        self.save("LBrise")

    def LBfall(self, gpio, level, tick):
        if (not self.LA):
            self.lcount += 1
        else:
            self.lcount -= 1
        self.LB = False
        self.save("LBfall")

    def RArise(self, gpio, level, tick):
        if (not self.RB):
            self.rcount += 1
        else:
            self.rcount -= 1
        self.RA = True
        self.save("RArise")

    def RAfall(self, gpio, level, tick):
        if (self.RB):
            self.rcount += 1
        else:
            self.rcount -= 1
        self.RA = False
        self.save("RAfall")

    def RBrise(self, gpio, level, tick):
        if (self.RA):
            self.rcount += 1
        else:
            self.rcount -= 1
        self.RB = True
        self.save("RBrise")

    def RBfall(self, gpio, level, tick):
        if (not self.RA):
            self.rcount += 1
        else:
            self.rcount -= 1
        self.RB = False
        self.save("RBfall")

"""
(a) How many counts per motor shaft rotation (rotation of the magnet disk)?
- 16

(b) How many north poles are thus on the magnet disk?
- 8

(c) How many counts per wheel shaft rotation (motor output)?
- 780

(d) What is the gear reduction in each motor (hint: it is very likely NOT 48 as labeled)?
- Left = 780 / 16 ~= 49
- Right = 773 / 16 ~= 48.3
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
