#! /usr/bin/python3

##--------------------------------------------------------------------\
#   ArrayCalculator  taylor_array.py
#
#   Taylor (n-bar) linear array synthesis. Holds the near-in sidelobes
#   close to a specified level while letting the far-out sidelobes decay
#   (unlike Dolph-Tschebyscheff, whose sidelobes are all equal). This is
#   the distribution most often used in practice for large arrays because
#   it trades a slightly wider beam for better aperture efficiency and
#   more realistic, decaying sidelobes. Reference: Balanis, Antenna Theory.
#
#   The parameter nbar sets how many near-in sidelobes are held near the
#   design level before the natural (uniform-like) decay takes over.
##--------------------------------------------------------------------\

from math import log10, sqrt, pi, radians, degrees
import numpy as np

from .array_common import ArrayCommon


class TaylorArray(ArrayCommon):
    def __init__(self, args):
        super().__init__(args)
        self.args = args

    # --- synthesis -----------------------------------------------------
    def voltage_ratio(self, sll_db):
        return 10.0 ** (sll_db / 20.0)

    def _zero(self, n, nbar, A, sigma):
        # nth zero of the Taylor pattern: scaled for n < nbar, integer beyond.
        if n < nbar:
            return sigma * sqrt(A ** 2 + (n - 0.5) ** 2)
        return float(n)

    def amplitudes(self, N, sll_db, nbar):
        # Taylor line-source aperture distribution sampled at the N element
        # positions. The distribution is
        #   I(p) = 1 + 2 * sum_{m=1}^{nbar-1} F(m) cos(2 pi m p)
        # where F(m) are the Taylor coefficients built from the pattern zeros
        # and p is the normalized element position. Verified numerically to
        # place the near-in sidelobes at the design level with decaying tails.
        if N < 2 or sll_db <= 0 or nbar < 1:
            raise ValueError("Taylor needs N >= 2, a positive SLL and nbar >= 1")
        R = self.voltage_ratio(sll_db)
        A = np.arccosh(R) / pi
        sigma = nbar / sqrt(A ** 2 + (nbar - 0.5) ** 2)

        Fm = []
        for m in range(1, nbar):
            num = 1.0
            for n in range(1, nbar):
                num *= (1.0 - (m ** 2) / (self._zero(n, nbar, A, sigma) ** 2))
            den = 1.0
            for n in range(1, nbar):
                if n != m:
                    den *= (1.0 - (m ** 2) / (n ** 2))
            Fm.append(((-1) ** (m + 1)) * 0.5 * num / den)
        Fm = np.array(Fm)

        n_idx = np.arange(N) - (N - 1) / 2.0
        p = n_idx / N
        amps = np.ones(N)
        for m in range(1, nbar):
            amps += 2.0 * Fm[m - 1] * np.cos(2.0 * pi * m * p)
        return np.abs(amps), R, sigma

    @staticmethod
    def nbar_minimum(sll_db):
        # Smallest nbar that keeps the Taylor distribution monotonic for a
        # given design level: nbar >= 2 A^2 + 1/2 (Hansen; Balanis).
        A = np.arccosh(10.0 ** (sll_db / 20.0)) / pi
        return int(np.ceil(2.0 * A ** 2 + 0.5))

    def achieved_sidelobe_db(self, amps):
        # Peak sidelobe the sampled distribution actually delivers, read
        # from its own array factor at d = lambda/2 broadside (the lobe
        # structure in psi does not depend on spacing or scan).
        N = len(amps)
        theta, af = self.fom_sweep(amps, positions=np.arange(N) * 0.5,
                                   phases=np.zeros(N))
        return self.peak_sidelobe(theta, self.to_db(af))

    def check_design_level(self, N, sll_db, nbar, amps, tol_db=1.0):
        # Taylor samples a continuous line source, so the design level is
        # only met when nbar suits both the level and the element count.
        # Say so when it is missed, rather than report the design value.
        achieved = self.achieved_sidelobe_db(amps)
        short = achieved + sll_db          # > 0: sidelobes above the design
        if short <= tol_db:
            return achieved
        nmin = self.nbar_minimum(sll_db)
        if nbar < nmin:
            why = ("nbar=%d is below the minimum of %d for a %g dB design "
                   "(nbar >= 2A^2 + 1/2); raise -nbar" % (nbar, nmin, sll_db))
        else:
            why = ("nbar=%d is too large for N=%d elements to sample the "
                   "Taylor line source accurately; lower -nbar, raise -N, or "
                   "use villeneuve_array (designed for discrete arrays)"
                   % (nbar, N))
        self.warn("peak sidelobe is %.2f dB, %.2f dB short of the -%g dB "
                  "design level: %s." % (achieved, short, sll_db, why))
        return achieved

    def directivity(self, N, d_over_lambda, amps):
        # Exact pattern-integral directivity: correct for any spacing
        # (including grating lobes) and any --scan angle.
        return self.directivity_integral(amps, d_over_lambda=d_over_lambda)

    def hpbw(self, N, amps):
        # Computed directly from the array factor (-3 dB crossings).
        return self.hpbw_rad(amps)

    # --- driver --------------------------------------------------------
    def taylor_array_calculator(self):
        N = self.args.elements
        sll_db = self.args.sidelobe_level
        nbar = self.args.nbar
        d_over_lambda = self.args.spacing

        amps, R, sigma = self.amplitudes(N, sll_db, nbar)
        amps_norm = self.normalize(amps)  # Taylor conventionally center-normalized (the default)

        hpbw_rad = self.hpbw(N, amps)
        D0 = self.directivity(N, d_over_lambda, amps)
        D0_db = 10.0 * log10(D0)
        sll_achieved = self.peak_sidelobe_db(amps)

        if not self.args.variable_return:
            self.value_print("N", N)
            self.value_print("Sidelobe level", sll_db, "dB")
            self.value_print("nbar", nbar)
            if self.args.verbose:
                self.value_print("R (voltage ratio)", R)
                self.value_print("sigma", sigma)
                self.list_print("Amplitudes (raw)", amps)
            self.list_print("Amplitudes (normalized)", amps_norm)
            self.report_spacing(d_over_lambda)
            self.print_hpbw(hpbw_rad)
            self.print_sidelobe(sll_achieved)
            self.value_print("Directivity", D0)
            self.value_print("Directivity", D0_db, "dB")
            self.warn_grating_lobes(amps)
        self.check_design_level(N, sll_db, nbar, amps)

        if getattr(self.args, "csv", None):
            self.export_pattern_csv(self.args.csv, amps_norm)
        if getattr(self.args, "plot", False):
            self.plot_pattern(amps_norm,
                              title="Taylor Array (N=%d, %g dB, nbar=%d)" % (N, sll_db, nbar),
                              sll_db=sll_db)

        if self.args.variable_return:
            # Achieved peak sidelobe (at this spacing and scan) and the
            # dilation factor sigma follow the three common values.
            return amps_norm, self.hpbw_out(hpbw_rad), D0_db, sll_achieved, float(sigma)