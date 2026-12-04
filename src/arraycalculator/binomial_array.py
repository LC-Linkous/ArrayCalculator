#! /usr/bin/python3

##--------------------------------------------------------------------\
#   ArrayCalculator    binomial_array.py
#
#   Binomial linear array synthesis. Amplitudes follow the binomial
#   coefficients (Pascal's triangle), giving a pattern with no sidelobes
#   at the cost of a wider main beam. Reference: Balanis, Antenna Theory.
##--------------------------------------------------------------------\

from math import comb, sqrt, degrees, log10
import numpy as np

from .array_common import ArrayCommon


class BinomialArray(ArrayCommon):
    def __init__(self, args):
        super().__init__(args)
        self.args = args

    # --- synthesis -----------------------------------------------------
    def amplitudes(self, N):
        # Binomial coefficients C(N-1, n), i.e. the (N-1)th row of Pascal's
        # triangle. These are the element excitation amplitudes.
        #
        # C(N-1, n) outgrows a float near N = 1030 (the run died with
        # "int too large to convert to float"). Above N = 1001 the row is
        # built from logarithms and scaled to a peak of 1 instead, which is
        # the same excitation; the outermost elements underflow to zero, as
        # they must (the true edge-to-centre ratio is below 1e-300).
        if N - 1 <= 1000:
            return np.array([comb(N - 1, n) for n in range(N)], dtype=float)
        n = np.arange(1, N)
        log_c = np.concatenate(([0.0], np.cumsum(np.log((N - n) / n))))
        return np.exp(log_c - log_c.max())

    def hpbw(self, N):
        # Half-power beamwidth for a binomial array with d = lambda/2,
        # broadside: HPBW ~= 1.06 / sqrt(N-1) radians (Balanis). The driver
        # reports the pattern-derived HPBW; this is shown with --verbose.
        return 1.06 / sqrt(N - 1)

    def directivity(self, N, d_over_lambda):
        # Balanis' closed-form *approximation* for the binomial array:
        # D0 ~= 1.77 * sqrt(1 + 2 L / lambda), L = (N-1) d. For d = lambda/2
        # this reduces to 1.77 * sqrt(N). It is a large-array fit and runs a
        # few percent high versus a direct pattern integral (e.g. N=6 gives
        # 4.34 vs ~4.06 integrated); kept here to match the EGRE 540 notes.
        L_over_lambda = (N - 1) * d_over_lambda
        return 1.77 * sqrt(1.0 + 2.0 * L_over_lambda)

    # --- driver --------------------------------------------------------
    def binomial_array_calculator(self):
        N = self.args.elements
        d_over_lambda = self.args.spacing  # fraction of a wavelength
        # The reported HPBW and directivity are the exact, pattern-derived
        # values (see ArrayCommon.taper_driver), so they hold for any
        # spacing or scan angle and do not jump when -d moves off 0.5. The
        # textbook closed forms (hpbw() and directivity() above) are
        # approximations that only apply at d = lambda/2 broadside; there
        # they are printed alongside, labelled, so the notes' figures stay
        # in view. Off lambda/2 or off broadside they do not exist, and
        # the lines are left out.
        reference = []
        if self.closed_form_valid():
            reference = [
                ("HPBW (closed-form approx.)", degrees(self.hpbw(N)), "deg"),
                ("Directivity (closed-form approx.)",
                 10.0 * log10(self.directivity(N, d_over_lambda)), "dB"),
            ]
        return self.taper_driver(self.amplitudes(N), "Binomial Array (N=%d)" % N,
                                 reference=reference, show_raw=self.args.verbose,
                                 sidelobe=False)
