#! /usr/bin/python3

##--------------------------------------------------------------------\
#   ArrayCalculator  cosine_array.py
#
#   Cosine (half-cosine) linear array: amplitudes follow a single cosine
#   lobe across the aperture, zero-ish at the edges and peak at center.
#   First sidelobe lands at about -23 dB -- a modest, smooth taper that
#   trades a little beamwidth for a ~10 dB sidelobe improvement over a
#   uniform array. Reference: Balanis, Antenna Theory.
##--------------------------------------------------------------------\

from math import pi
import numpy as np

from .array_common import ArrayCommon


class CosineArray(ArrayCommon):
    def __init__(self, args):
        super().__init__(args)
        self.args = args

    # --- synthesis -----------------------------------------------------
    def amplitudes(self, N):
        # Single cosine lobe sampled at the element positions: a(n) =
        # cos(pi * p), p in (-1/2, 1/2) across the aperture.
        n = np.arange(N) - (N - 1) / 2.0
        return np.abs(np.cos(pi * n / N))

    def hpbw(self, N):
        amps = self.amplitudes(N)
        return self.hpbw_rad(amps)

    def directivity(self, N, d_over_lambda, amps):
        # Exact pattern-integral directivity: correct for any spacing
        # (including grating lobes) and any --scan angle.
        return self.directivity_integral(amps, d_over_lambda=d_over_lambda)

    # --- driver --------------------------------------------------------
    def cosine_array_calculator(self):
        N = self.args.elements
        return self.taper_driver(self.amplitudes(N), "Cosine Array (N=%d)" % N)
