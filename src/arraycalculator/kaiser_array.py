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


def _log_i0(x):
    # log of the modified Bessel function I0(x), x >= 0, without overflow.
    #
    # I0 grows like exp(x): it passes the largest float at x = 713, and the
    # Kaiser taper is a ratio of two such values. Working with log I0 keeps
    # that ratio exact for any beta. (The previous version summed the power
    # series with a cap of 200 terms, which silently returned wrong tapers
    # from beta of about 300: 12 digits correct at beta = 250, the wrong
    # order of magnitude at beta = 600.)
    #
    #   x <= 30 : power series  I0 = sum_k [(x/2)^k / k!]^2
    #   x  > 30 : asymptotic    I0 = exp(x) / sqrt(2 pi x) *
    #                                sum_k [(2k-1)!!]^2 / (k! (8x)^k)
    # Both are accurate to rounding in their range.
    x = np.atleast_1d(np.asarray(x, dtype=float))
    out = np.empty_like(x)
    small = x <= 30.0
    xs = x[small]
    total = np.ones_like(xs)
    term = np.ones_like(xs)
    for k in range(1, 200):                 # x <= 30 converges in < 70 terms
        term = term * (xs / (2.0 * k)) ** 2
        total = total + term
        if np.all(term <= 1e-17 * total):
            break
    out[small] = np.log(total)
    xl = x[~small]
    total = np.ones_like(xl)
    term = np.ones_like(xl)
    for k in range(1, 30):                  # terms shrink until k ~ 2x
        term = term * (2 * k - 1) ** 2 / (k * 8.0 * xl)
        total = total + term
        if np.all(term <= 1e-17 * total):
            break
    out[~small] = xl - 0.5 * np.log(2.0 * np.pi * xl) + np.log(total)
    return out


def _i0(x):
    # I0(x) itself (overflows to inf beyond x = 713; use _log_i0 for ratios).
    with np.errstate(over="ignore"):
        return np.exp(_log_i0(x)).reshape(np.shape(x))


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
        arg = beta * np.sqrt(np.clip(1.0 - ratio ** 2, 0.0, None))
        # I0(arg) / I0(beta) as exp(log I0 - log I0): exact for any beta.
        # Far-out elements of a very sharp taper underflow to zero.
        log_amps = _log_i0(arg) - _log_i0(beta)
        if log_amps.max() < -650.0:
            # Even N with a huge beta: no element sits at the centre, and
            # even the strongest is below the smallest float (N=2, beta=1000
            # is exp(-993)). Only the ratios matter, so rescale to a peak
            # of 1 rather than return all zeros.
            log_amps = log_amps - log_amps.max()
        return np.exp(log_amps)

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
