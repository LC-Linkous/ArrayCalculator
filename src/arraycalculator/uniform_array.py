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

    def hpbw(self, N, d_over_lambda):
        # Read directly from the array factor (-3 dB crossings), so it holds
        # for any N, spacing and --scan angle, including endfire.
        return self.hpbw_rad(self.amplitudes(N))

    def directivity(self, N, d_over_lambda):
        # Exact pattern-integral directivity. Equals N at d = lambda/2
        # broadside and ~2 N d / lambda below the grating-lobe onset, but
        # stays correct when grating lobes appear or the beam is steered
        # (endfire roughly doubles it).
        return self.directivity_integral(self.amplitudes(N),
                                         d_over_lambda=d_over_lambda)

    # --- driver --------------------------------------------------------
    def uniform_array_calculator(self):
        N = self.args.elements
        return self.taper_driver(self.amplitudes(N), "Uniform Array (N=%d)" % N)
