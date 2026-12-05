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

    # --- driver --------------------------------------------------------
    def cosine_squared_array_calculator(self):
        N = self.args.elements
        return self.taper_driver(self.amplitudes(N), "Cosine-Squared Array (N=%d)" % N)
