#! /usr/bin/python3

##--------------------------------------------------------------------\
#   ArrayCalculator  woodward_lawson_array.py
#
#   Woodward-Lawson shaped-beam synthesis. Unlike every other method in
#   this calculator (which produce a pencil beam with controlled
#   sidelobes), Woodward-Lawson designs an array to APPROXIMATE an
#   arbitrary desired pattern shape. It samples the desired pattern at a
#   set of orthogonal beam positions and sums one "composing" (sinc-like)
#   beam per sample, each steered to its sample point and weighted by the
#   desired amplitude there. The element excitations are the superposition
#   of those composing beams.
#
#   Two standard target shapes are built in:
#     * flat-top  : uniform amplitude across scan +/- sector, floor outside
#     * cosecant^2: classic one-sided radar ground-coverage pattern. Power
#                   ~ csc^2(elevation), peak at --scan, filling --sector
#                   degrees on the side away from broadside (see _target)
#
#   The excitations are complex (amplitude AND phase); every output
#   (pattern CSV, plot, directivity) uses the full complex excitation.
#
#   Reference: Woodward & Lawson (1948); Balanis, Antenna Theory.
##--------------------------------------------------------------------\

from math import cos, pi, radians
import numpy as np

from .array_common import ArrayCommon


class WoodwardLawsonArray(ArrayCommon):
    def __init__(self, args):
        super().__init__(args)
        self.args = args

    # --- desired pattern targets --------------------------------------
    def _target(self, theta_deg):
        # Desired |pattern| (linear amplitude) as a function of theta (deg),
        # theta measured from the array axis.
        shape = getattr(self.args, "shape", "flat_top")
        center = getattr(self.args, "scan", 90.0)
        sector = getattr(self.args, "sector", 30.0)
        floor = getattr(self.args, "floor", 0.0)        # linear floor outside
        th = np.asarray(theta_deg, dtype=float)
        out = np.full_like(th, floor)
        if shape == "flat_top":
            # sector is the half-width around the scan angle
            inside = (th >= center - sector) & (th <= center + sector)
            out[inside] = 1.0
        elif shape == "cosecant_squared":
            # Treat broadside (theta = 90) as the horizon, so the elevation
            # of direction theta is eps = 90 - theta and sin(eps) = cos(theta).
            # The beam peaks at theta = scan (eps0 = 90 - scan, which must be
            # nonzero) and the amplitude falls as
            #   csc(eps) / csc(eps0) = cos(scan) / cos(theta)
            # (power ~ csc^2) across a fill region `sector` degrees wide on
            # the side away from the horizon: theta in [scan - sector, scan]
            # for scan < 90 (looking up), or [scan, scan + sector] for
            # scan > 90 (looking down). The opposite side of broadside gets
            # only the floor, so the target is one-sided by construction.
            if np.isclose(center, 90.0):
                raise ValueError("cosecant_squared needs --scan away from 90 "
                                 "(the peak must sit off the horizon, e.g. --scan 80)")
            if center < 90.0:
                lo, hi = max(center - sector, 0.0), center
            else:
                lo, hi = center, min(center + sector, 180.0)
            inside = (th >= lo) & (th <= hi)
            val = cos(radians(center)) / np.cos(np.radians(th[inside]))
            out[inside] = np.clip(val, 0.0, 1.0)
        else:
            raise ValueError("unknown shape %r" % shape)
        return out

    # --- synthesis -----------------------------------------------------
    def amplitudes(self, N, d_over_lambda=None):
        # Composing-beam sample points: an N-element array has N orthogonal
        # beams, spaced evenly in cos(theta). We sample the desired pattern
        # at those angles and superpose one steered composing beam per sample.
        # Returns COMPLEX excitations.
        if d_over_lambda is None:
            d_over_lambda = self.args.spacing
        m = np.arange(N) - (N - 1) / 2.0
        # orthogonal sample directions in cos(theta) space:
        #   cos(theta_m) = m / (N * d/lambda)
        cos_tm = m / (N * d_over_lambda)
        valid = np.abs(cos_tm) <= 1.0                  # only real (visible) angles
        theta_m = np.degrees(np.arccos(np.clip(cos_tm, -1.0, 1.0)))
        b_m = np.where(valid, self._target(theta_m), 0.0)   # desired samples
        if not np.any(b_m):
            raise ValueError(
                "no composing beam falls inside the shaped sector: the N=%d "
                "sample directions are %.1f deg apart near broadside; widen "
                "--sector, raise -N, or set a nonzero --floor" %
                (N, np.degrees(1.0 / (N * d_over_lambda))))

        # The array factor is AF = sum_n a_n exp(+j 2 pi x_n cos(theta)) with
        # x_n = n d/lambda, so a composing beam that peaks at cos(theta_m)
        # needs the conjugate phase:
        #   a_n = (1/N) sum_m b_m exp(-j 2 pi x_n cos(theta_m))
        #       = (1/N) sum_m b_m exp(-j 2 pi m n / N).
        #
        # With m = k - c and n = l - c (c = (N-1)/2, k and l = 0..N-1) the
        # exponent factors as
        #   -2 pi m n / N = -2 pi k l / N + 2 pi c (k + l) / N - 2 pi c^2 / N,
        # so the whole superposition is one length-N FFT.
        c = (N - 1) / 2.0
        idx = np.arange(N)
        twist = np.exp(2j * pi * c * idx / N)
        amps = twist * np.exp(-2j * pi * c * c / N) * np.fft.fft(b_m * twist) / N
        # for a target symmetric about broadside the excitations are real
        # (but can be negative, i.e. 180 deg phase)
        return amps

    # --- driver --------------------------------------------------------
    def woodward_lawson_array_calculator(self):
        N = self.args.elements
        d_over_lambda = self.args.spacing
        shape = getattr(self.args, "shape", "flat_top")
        amps_c = self.amplitudes(N, d_over_lambda)       # complex excitation

        design = ["[*] Target shape = %s" % shape]
        if self.args.verbose:
            # Accepted but probably not what was meant.
            sector = getattr(self.args, "sector", 30.0)
            floor = getattr(self.args, "floor", 0.0)
            if sector > 180.0:
                design.append("[!] Warning: --sector %g deg is wider than the whole "
                              "0..180 deg pattern; it acts as 180." % sector)
            if floor >= 1.0:
                design.append("[!] Warning: --floor %g is at or above the shaped "
                              "beam's own level (1.0), so the pattern outside the "
                              "sector is no lower than inside it." % floor)
        # Shaped beam: returns (amplitudes, phase_deg, directivity_dB); see
        # ArrayCommon.taper_driver.
        return self.taper_driver(np.abs(amps_c),
                                 "Woodward-Lawson (%s, N=%d)" % (shape, N),
                                 design=design, phases=np.angle(amps_c), shaped=True)
