#! /usr/bin/python3

##--------------------------------------------------------------------\
#   ArrayCalculator  hamming_array.py
#
#   Hamming linear array: a(n) = 0.54 + 0.46 cos(2 pi p). The pedestal is
#   tuned to cancel the nearest sidelobe, pushing the peak sidelobe down
#   to roughly -40 to -42 dB (it improves with N). Unlike Hann, the far
#   sidelobes do not decay as fast because the edge amplitudes are not
#   driven to zero. Reference: Balanis, Antenna Theory; Harris (1978).
##--------------------------------------------------------------------\

from math import pi
import numpy as np

from .array_common import ArrayCommon


class HammingArray(ArrayCommon):
    def __init__(self, args):
        super().__init__(args)
        self.args = args

    # --- synthesis -----------------------------------------------------
    def amplitudes(self, N):
        # Raised cosine with the classic 0.54/0.46 Hamming pedestal.
        x = self.window_x(N)   # n/N (default) or n/(N-1); see --window-def
        return 0.54 + 0.46 * np.cos(2.0 * pi * x)

    def hpbw(self, N):
        amps = self.amplitudes(N)
        return self.hpbw_rad(amps)

    def directivity(self, N, d_over_lambda, amps):
        # Exact pattern-integral directivity: correct for any spacing
        # (including grating lobes) and any --scan angle.
        return self.directivity_integral(amps, d_over_lambda=d_over_lambda)

    # --- driver --------------------------------------------------------
    def hamming_array_calculator(self):
        N = self.args.elements
        return self.taper_driver(self.amplitudes(N), "Hamming Array (N=%d)" % N)
