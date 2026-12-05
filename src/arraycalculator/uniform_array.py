#! /usr/bin/python3

##--------------------------------------------------------------------\
#   ArrayCalculator  uniform_array.py
#
#   Uniform linear array: all elements excited equally. This is the
#   reference case in the EGRE 540 notes -- narrowest beamwidth and
#   highest directivity of the classic distributions, at the cost of the
#   highest sidelobes (~ -13.2 dB). Reference: Balanis, Antenna Theory.
##--------------------------------------------------------------------\

import numpy as np

from .array_common import ArrayCommon


class UniformArray(ArrayCommon):
    def __init__(self, args):
        super().__init__(args)
        self.args = args

    # --- synthesis -----------------------------------------------------
    def amplitudes(self, N):
        # Every element fed equally.
        return np.ones(N, dtype=float)

    # --- driver --------------------------------------------------------
    def uniform_array_calculator(self):
        N = self.args.elements
        return self.taper_driver(self.amplitudes(N), "Uniform Array (N=%d)" % N)
