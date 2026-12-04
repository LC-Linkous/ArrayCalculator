#! /usr/bin/python3

##--------------------------------------------------------------------\
#   ArrayCalculator  villeneuve_array.py
#
#   Villeneuve n-bar linear array synthesis. The discrete-array analog of
#   the Taylor n-bar line source: it holds the first nbar sidelobes near a
#   design level and lets the rest decay, but derives the pattern zeros
#   for a finite set of N elements directly (a Dolph-Tschebyscheff-style
#   discrete pattern), rather than sampling a continuous line-source
#   distribution as Taylor does. For small/moderate N this places the
#   near-in sidelobes more accurately than sampled Taylor; as N grows the
#   two converge. Reference: Villeneuve (1984); Balanis, Antenna Theory.
#
#   Construction: the discrete (N-element) array has N-1 pattern zeros.
#   Villeneuve keeps the inner zeros at the Dolph-Tschebyscheff (equal-
#   ripple) locations, stretched by a factor sigma so that the nbar-th
#   zero lands on the uniform-array integer location; the outer zeros are
#   left at the uniform-array integers n = nbar .. (so the far sidelobes
#   decay like a uniform array). The excitations are the inverse DFT of
#   the resulting zero pattern.
##--------------------------------------------------------------------\

from math import log10, sqrt, pi, radians, degrees
import numpy as np

from .array_common import ArrayCommon


class VilleneuveArray(ArrayCommon):
    def __init__(self, args):
        super().__init__(args)
        self.args = args

    # --- synthesis -----------------------------------------------------
    def voltage_ratio(self, sll_db):
        return 10.0 ** (sll_db / 20.0)

    def amplitudes(self, N, sll_db, nbar):
        # An N-element array factor is a degree-(N-1) polynomial in
        # z = exp(j psi); it has exactly N-1 zeros on the unit circle,
        # symmetric about psi = pi. We place them and recover the element
        # excitations as the polynomial coefficients.
        if N < 2 or sll_db <= 0:
            raise ValueError("Villeneuve needs N >= 2 and a positive SLL")
        if not 1 <= nbar <= (N + 1) // 2:
            raise ValueError("nbar must be in 1..(N+1)//2 = %d for N=%d "
                             "(inner zeros would overlap their mirror images)"
                             % ((N + 1) // 2, N))
        R = self.voltage_ratio(sll_db)
        P = N - 1                      # number of pattern zeros

        # Uniform-array zeros are evenly spaced: psi_n = 2 pi n / N,
        # n = 1 .. N-1  (i.e. all the grating-free nulls of a uniform array).
        n = np.arange(1, N)            # 1 .. N-1
        psi_uniform = 2.0 * np.pi * n / N

        # Dolph-Tschebyscheff (equal-ripple) zeros for the same N: the nulls
        # of T_P(x0 cos(psi/2)). x0 cos(psi_m/2) = cos((2m-1) pi / (2P)).
        x0 = np.cosh(np.arccosh(R) / P)
        m = np.arange(1, P + 1)
        psi_dolph = 2.0 * np.arccos(
            np.clip(np.cos((2 * m - 1) * np.pi / (2 * P)) / x0, -1.0, 1.0))
        psi_dolph = np.sort(psi_dolph)     # ascending in (0, 2pi)

        # Villeneuve stretch sigma: scale the inner Dolph zeros so the nbar-th
        # one lands on the uniform integer location; keep uniform zeros beyond
        # nbar so the far sidelobes decay like a uniform array.
        sigma = psi_uniform[nbar - 1] / psi_dolph[nbar - 1]

        psi_zeros = psi_uniform.copy()
        # inner zeros 1..nbar-1 (and their mirror images about pi) take the
        # stretched-Dolph locations; the rest stay uniform.
        for k in range(nbar - 1):
            psi_zeros[k] = sigma * psi_dolph[k]
            psi_zeros[N - 2 - k] = 2.0 * np.pi - sigma * psi_dolph[k]

        # Recover the excitations from the zeros. Multiplying out the N-1
        # factors (z - z_m) one by one (np.poly) loses all precision once N
        # passes about 70, so instead evaluate the polynomial at N points
        # on the unit circle and invert with a DFT, which is exact for a
        # degree-(N-1) polynomial and stable for any N.
        #
        # Sample points psi_k = 2 pi (k + 1/2) / N sit midway between the
        # uniform zeros, so no factor vanishes. There the all-uniform
        # polynomial is (z^N - 1) / (z - 1) = -2 / (z - 1); swapping each
        # moved zero in for its uniform original is a ratio of two factors.
        z = np.exp(1j * 2.0 * np.pi * (np.arange(N) + 0.5) / N)
        values = -2.0 / (z - 1.0)
        moved = np.flatnonzero(psi_zeros != psi_uniform)
        for k in moved:
            values = values * (z - np.exp(1j * psi_zeros[k])) \
                            / (z - np.exp(1j * psi_uniform[k]))
        # values_k = sum_n c_n z_k^n  =>  c_n = exp(-j pi n / N) * DFT / N
        n_el = np.arange(N)
        coeffs = np.exp(-1j * np.pi * n_el / N) * np.fft.fft(values) / N
        amps = np.abs(np.real(coeffs))
        amps = 0.5 * (amps + amps[::-1])   # enforce symmetry numerically
        return amps, R, sigma

    def directivity(self, N, d_over_lambda, amps):
        # Exact pattern-integral directivity: correct for any spacing
        # (including grating lobes) and any --scan angle.
        return self.directivity_integral(amps, d_over_lambda=d_over_lambda)

    def hpbw(self, N, amps):
        return self.hpbw_rad(amps)

    # --- driver --------------------------------------------------------
    def villeneuve_array_calculator(self):
        N = self.args.elements
        sll_db = self.args.sidelobe_level
        nbar = self.args.nbar
        d_over_lambda = self.args.spacing

        amps, R, sigma = self.amplitudes(N, sll_db, nbar)
        amps_norm = self.normalize(amps)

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

        if getattr(self.args, "csv", None):
            self.export_pattern_csv(self.args.csv, amps_norm)
        if getattr(self.args, "plot", False):
            self.plot_pattern(amps_norm,
                              title="Villeneuve Array (N=%d, %g dB, nbar=%d)" % (N, sll_db, nbar),
                              sll_db=sll_db)

        if self.args.variable_return:
            # Achieved peak sidelobe (at this spacing and scan) and the
            # dilation factor sigma follow the three common values.
            return amps_norm, self.hpbw_out(hpbw_rad), D0_db, sll_achieved, float(sigma)
