#! /usr/bin/python3

##--------------------------------------------------------------------\
#   ArrayCalculator  cosine_squared_array.py
#
#   Cosine-squared (raised-cosine) linear array: the square of the cosine
#   taper. Smoother edges than plain cosine push the first sidelobe down
#   to about -31 dB at the cost of a wider main beam. Mathematically this
#   is the same distribution as the Hann window (cos^2 == 0.5 + 0.5 cos),
#   provided here under its antenna-theory name. Reference: Balanis,
#   Antenna Theory.
##--------------------------------------------------------------------\

from math import pi
import numpy as np

from .array_common import ArrayCommon


class CosineSquaredArray(ArrayCommon):
    def __init__(self, args):
        super().__init__(args)
        self.args = args

    # --- synthesis -----------------------------------------------------
    def amplitudes(self, N):
        # Square of the single cosine lobe.
        n = np.arange(N) - (N - 1) / 2.0
        return np.cos(pi * n / N) ** 2

    def hpbw(self, N):
        amps = self.amplitudes(N)
        return self.hpbw_rad(amps)

    def directivity(self, N, d_over_lambda, amps):
        # Exact pattern-integral directivity: correct for any spacing
        # (including grating lobes) and any --scan angle.
        return self.directivity_integral(amps, d_over_lambda=d_over_lambda)

    # --- driver --------------------------------------------------------
    def cosine_squared_array_calculator(self):
        N = self.args.elements
        return self.taper_driver(self.amplitudes(N), "Cosine-Squared Array (N=%d)" % N)
