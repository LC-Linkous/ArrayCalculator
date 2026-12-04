#! /usr/bin/python3

##--------------------------------------------------------------------\
#   ArrayCalculator  hann_array.py
#
#   Hann (raised-cosine) linear array: a(n) = 0.5 + 0.5 cos(2 pi p). The
#   first sidelobe sits near -31 dB with fast-decaying tails. Note this
#   is mathematically identical to the cosine-squared distribution
#   (0.5 + 0.5 cos(2x) == cos^2(x)); it is provided under both names
#   because both appear in the literature -- the amplitudes and pattern
#   are the same. Reference: Balanis, Antenna Theory; Harris (1978).
##--------------------------------------------------------------------\

from math import pi
import numpy as np

from .array_common import ArrayCommon


class HannArray(ArrayCommon):
    def __init__(self, args):
        super().__init__(args)
        self.args = args

    # --- synthesis -----------------------------------------------------
    def amplitudes(self, N):
        # Raised cosine on a half pedestal.
        x = self.window_x(N)   # n/N (default) or n/(N-1); see --window-def
        return 0.5 + 0.5 * np.cos(2.0 * pi * x)

    def hpbw(self, N):
        amps = self.amplitudes(N)
        return self.hpbw_rad(amps)

    def directivity(self, N, d_over_lambda, amps):
        # Exact pattern-integral directivity: correct for any spacing
        # (including grating lobes) and any --scan angle.
        return self.directivity_integral(amps, d_over_lambda=d_over_lambda)

    # --- driver --------------------------------------------------------
    def hann_array_calculator(self):
        N = self.args.elements
        return self.taper_driver(self.amplitudes(N), "Hann Array (N=%d)" % N)
