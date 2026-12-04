#! /usr/bin/python3

##--------------------------------------------------------------------\
#   ArrayCalculator  blackman_array.py
#
#   Blackman linear array: a three-term cosine taper,
#   a(n) = 0.42 + 0.5 cos(2 pi p) + 0.08 cos(4 pi p). The extra term
#   suppresses sidelobes to roughly -56 to -58 dB -- the lowest of the
#   closed-form tapers here -- at the cost of the widest main beam and
#   lowest aperture efficiency. Reference: Balanis, Antenna Theory;
#   Harris (1978).
##--------------------------------------------------------------------\

from math import pi
import numpy as np

from .array_common import ArrayCommon


class BlackmanArray(ArrayCommon):
    def __init__(self, args):
        super().__init__(args)
        self.args = args

    # --- synthesis -----------------------------------------------------
    def amplitudes(self, N):
        # Classic (unexact) Blackman three-term coefficients.
        x = self.window_x(N)   # n/N (default) or n/(N-1); see --window-def
        return (0.42
                + 0.5 * np.cos(2.0 * pi * x)
                + 0.08 * np.cos(4.0 * pi * x))

    def hpbw(self, N):
        amps = self.amplitudes(N)
        return self.hpbw_rad(amps)

    def directivity(self, N, d_over_lambda, amps):
        # Exact pattern-integral directivity: correct for any spacing
        # (including grating lobes) and any --scan angle.
        return self.directivity_integral(amps, d_over_lambda=d_over_lambda)

    # --- driver --------------------------------------------------------
    def blackman_array_calculator(self):
        N = self.args.elements
        return self.taper_driver(self.amplitudes(N), "Blackman Array (N=%d)" % N)
