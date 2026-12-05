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

from .array_common import ArrayCommon, MAX_NBAR, MAX_SIDELOBE_DB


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

    def coefficients(self, sll_db, nbar):
        # F_1 .. F_{nbar-1}: the Taylor pattern at its integer sample points.
        R = self.voltage_ratio(sll_db)
        A = np.arccosh(R) / pi
        sigma = nbar / sqrt(A ** 2 + (nbar - 0.5) ** 2)
        # Coefficients of the Taylor pattern at its integer sample points,
        #   F_m = [(nbar-1)!]^2 / ((nbar-1+m)! (nbar-1-m)!)
        #         * prod_{n=1}^{nbar-1} (1 - m^2 / z_n^2),   m = 1 .. nbar-1,
        # with z_n the dilated zeros. The factorial ratio and the product
        # are each astronomically large or small for big nbar (the plain
        # products overflowed to NaN near nbar = 2000 and the nested Python
        # loops took minutes), so both are accumulated as logarithms, with
        # the sign of the product tracked separately, a block of m at a time.
        m = np.arange(1, nbar)
        z2 = sigma ** 2 * (A ** 2 + (m - 0.5) ** 2)          # z_n^2, n = 1..nbar-1
        log_fact = np.concatenate(([0.0], np.cumsum(np.log(np.arange(1, 2 * nbar)))))
        log_ratio = 2.0 * log_fact[nbar - 1] - log_fact[nbar - 1 + m] - log_fact[nbar - 1 - m]
        Fm = np.empty(nbar - 1)
        block = max(1, (1 << 22) // max(nbar - 1, 1))
        for i in range(0, nbar - 1, block):
            terms = 1.0 - (m[i:i + block, None] ** 2.0) / z2[None, :]
            sign = np.prod(np.sign(terms), axis=1)
            with np.errstate(divide="ignore"):
                log_mag = np.sum(np.log(np.abs(terms)), axis=1)
            Fm[i:i + block] = sign * np.exp(log_ratio[i:i + block] + log_mag)
        return Fm

    def amplitudes(self, N, sll_db, nbar):
        # Taylor line-source aperture distribution sampled at the N element
        # positions. The distribution is
        #   I(p) = 1 + 2 * sum_{m=1}^{nbar-1} F(m) cos(2 pi m p)
        # where F(m) are the Taylor coefficients built from the pattern zeros
        # and p is the normalized element position. Verified numerically to
        # place the near-in sidelobes at the design level with decaying tails.
        if N < 2 or sll_db <= 0 or nbar < 1:
            raise ValueError("Taylor needs N >= 2, a positive SLL and nbar >= 1")
        if nbar > MAX_NBAR or sll_db > MAX_SIDELOBE_DB:
            raise ValueError("Taylor needs nbar <= %d and SLL <= %g dB"
                             % (MAX_NBAR, MAX_SIDELOBE_DB))
        R = self.voltage_ratio(sll_db)
        A = np.arccosh(R) / pi
        sigma = nbar / sqrt(A ** 2 + (nbar - 0.5) ** 2)

        Fm = self.coefficients(sll_db, nbar)
        m = np.arange(1, nbar)

        # Element excitations: a_n = 1 + 2 sum_m F_m cos(2 pi m p_n), with
        # p_n = (n - (N-1)/2) / N.
        n_idx = np.arange(N) - (N - 1) / 2.0
        if N * (nbar - 1) <= 2_000_000:
            amps = 1.0 + 2.0 * (np.cos(2.0 * pi * np.outer(n_idx / N, m)) @ Fm) \
                if nbar > 1 else np.ones(N)
        else:
            # The same sum as one length-N FFT: exp(j 2 pi m p_n) =
            # exp(j 2 pi m n / N) exp(-j pi m (N-1) / N); terms with m >= N
            # alias onto m mod N.
            coeff = np.zeros(N, dtype=complex)
            np.add.at(coeff, m % N, Fm * np.exp(-1j * pi * m * (N - 1) / N))
            amps = 1.0 + 2.0 * np.real(np.fft.ifft(coeff) * N)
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
        amps, R, sigma = self.amplitudes(N, sll_db, nbar)

        design = [("Sidelobe level", sll_db, "dB"), ("nbar", nbar)]
        if self.args.verbose:
            design += [("R (voltage ratio)", R), ("sigma", sigma)]
        # Returns (amplitudes, hpbw_deg, directivity_dB, achieved peak
        # sidelobe, sigma); see ArrayCommon.taper_driver.
        return self.taper_driver(
            amps, "Taylor Array (N=%d, %g dB, nbar=%d)" % (N, sll_db, nbar),
            design=design, show_raw=self.args.verbose, plot_sll=sll_db,
            checks=[lambda: self.check_design_level(N, sll_db, nbar, amps)],
            extra_returns=(float(sigma),))
