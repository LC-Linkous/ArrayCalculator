#! /usr/bin/python3

##--------------------------------------------------------------------\
#   ArrayCalculator  kaiser_array.py
#
#   Kaiser (Kaiser-Bessel) linear array: a one-parameter taper whose
#   shape parameter beta trades main-beam width against sidelobe level
#   continuously. It is the closed-form taper that comes closest to the
#   prolate-spheroidal optimum, and the natural bridge between the fixed
#   window tapers (triangular, Hann, ...) and the parametric synthesis
#   methods (Dolph, Taylor): small beta -> near-uniform (high sidelobes,
#   narrow beam); large beta -> heavy taper (low sidelobes, wide beam).
#
#       a(n) = I0( beta * sqrt(1 - (2 n / (N-1))^2) ) / I0(beta)
#
#   with n = -(N-1)/2 .. (N-1)/2 and I0 the modified Bessel function of
#   the first kind, order 0. Reference: Balanis, Antenna Theory; Kaiser
#   (1974); Harris (1978).
##--------------------------------------------------------------------\

import numpy as np

from .array_common import ArrayCommon


def _i0(x):
    # Modified Bessel I0 via the standard series; vectorized over x. Converges
    # quickly for the beta range of interest (0..~12). Avoids a SciPy dep.
    x = np.asarray(x, dtype=float)
    total = np.ones_like(x)
    term = np.ones_like(x)
    k = 1
    while True:
        term = term * (x / (2.0 * k)) ** 2
        total = total + term
        if np.all(term < 1e-12 * np.maximum(total, 1e-12)):
            break
        k += 1
        if k > 200:
            break
    return total


class KaiserArray(ArrayCommon):
    def __init__(self, args):
        super().__init__(args)
        self.args = args

    # --- synthesis -----------------------------------------------------
    def amplitudes(self, N, beta=None):
        if beta is None:
            beta = getattr(self.args, "beta", 6.0)
        n = np.arange(N) - (N - 1) / 2.0
        ratio = 2.0 * n / (N - 1) if N > 1 else np.zeros(N)
        return _i0(beta * np.sqrt(np.clip(1.0 - ratio ** 2, 0.0, None))) / _i0(beta)

    def hpbw(self, N, beta=None):
        amps = self.amplitudes(N, beta)
        return self.hpbw_rad(amps)

    def directivity(self, N, d_over_lambda, amps):
        # Exact pattern-integral directivity: correct for any spacing
        # (including grating lobes) and any --scan angle.
        return self.directivity_integral(amps, d_over_lambda=d_over_lambda)

    # --- driver --------------------------------------------------------
    def kaiser_array_calculator(self):
        N = self.args.elements
        beta = getattr(self.args, "beta", 6.0)
        return self.taper_driver(self.amplitudes(N, beta),
                                 "Kaiser Array (N=%d, beta=%g)" % (N, beta),
                                 design=[("beta", beta)])
