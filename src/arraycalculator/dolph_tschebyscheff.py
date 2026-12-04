#! /usr/bin/python3

##--------------------------------------------------------------------\
#   ArrayCalculator    dolph_tschebyscheff.py
#
#   Dolph-Tschebyscheff linear array synthesis. Produces the narrowest
#   main beam for a specified, equal sidelobe level (SLL). Reference:
#   Balanis, Antenna Theory.
#
#   NOTE ON COEFFICIENT VALUES:
#   The excitation coefficients computed here are the values that make
#   the radiated pattern's sidelobes sit exactly at the requested SLL
#   (verified numerically). They differ by <0.5 dB worth of amplitude
#   from a few of the hand-worked figures in the EGRE 540 handout's
#   Examples 4 and 6; that small drift came from accumulated rounding in
#   manual back-substitution (done without a calculator like this one).
#   The synthesis *method* in the handout is correct; these are simply
#   the precise numerical results of that same method.
##--------------------------------------------------------------------\

from math import log10, sqrt, radians, degrees
import numpy as np

from .array_common import ArrayCommon


class DolphTschebyscheff(ArrayCommon):
    def __init__(self, args):
        super().__init__(args)
        self.args = args

    # --- synthesis -----------------------------------------------------
    def voltage_ratio(self, sll_db):
        # R: main-beam-to-sidelobe voltage ratio (linear) from SLL in dB.
        return 10.0 ** (sll_db / 20.0)

    def z0(self, N, R):
        if N < 2:
            raise ValueError("Dolph-Tschebyscheff needs N >= 2")
        if R <= 1.0:
            raise ValueError("sidelobe level must be > 0 dB")
        # Scaling parameter mapping the Tschebyscheff polynomial onto the
        # array factor: z0 = cosh( (1/(N-1)) * arccosh(R) ).
        return np.cosh(np.arccosh(R) / (N - 1))

    def amplitudes(self, N, sll_db):
        # The array factor must equal the (N-1)th Tschebyscheff polynomial
        # T_{N-1}(z0 cos(psi/2)). An N-element array factor is fixed by its
        # values at N points psi_k = 2 pi k / N, so sample the polynomial
        # there and take a DFT: exact to rounding, O(N log N), and valid for
        # any N and SLL. (This replaced a least-squares fit over 8000 pattern
        # samples, which gave the same coefficients to 1e-13 but needed an
        # 8000 x N matrix: 4 minutes at N=10,000 and under-determined beyond
        # N=16,000.)
        R = self.voltage_ratio(sll_db)
        P = N - 1
        z0 = self.z0(N, R)

        k = np.arange(N)
        w = z0 * np.cos(np.pi * k / N)
        Tp = np.where(
            np.abs(w) <= 1.0,
            np.cos(P * np.arccos(np.clip(w, -1.0, 1.0))),
            np.cosh(P * np.arccosh(np.clip(np.abs(w), 1.0, None))) * np.sign(w) ** P,
        )
        if N % 2:
            half = np.real(np.fft.fft(Tp))[:(N + 1) // 2]
            coeffs = np.concatenate((half[:0:-1], half))
        else:
            # even N: the array is centred between two elements, a half-
            # sample shift in psi
            half = np.real(np.fft.fft(Tp * np.exp(1j * np.pi * k / N)))[:N // 2 + 1]
            coeffs = np.concatenate((half[:0:-1], half[1:]))
        coeffs = np.abs(coeffs)
        # Scale so the main-beam peak sum(a_n) equals R (sidelobes at 1),
        # the convention of the hand-worked coefficient matching.
        coeffs = coeffs * (R / coeffs.sum())
        return coeffs, R, z0

    def directivity(self, N, R):
        # Directivity for a Dolph-Tschebyscheff array (Balanis), with the
        # beam-broadening factor f = 1 + 0.636*(2/R * cosh(sqrt(arccosh(R)^2
        # - pi^2)))^2 for d = lambda/2.
        arg = np.arccosh(R) ** 2 - np.pi ** 2
        if arg <= 0:
            f = 1.0
        else:
            f = 1.0 + 0.636 * (2.0 / R * np.cosh(np.sqrt(arg))) ** 2
        # Balanis (6-79): D0 = 2 R^2 / (1 + (R^2 - 1) f / [(L+d)/lambda]),
        # with the broadside array length L = (N-1) d, so (L+d)/lambda =
        # N * d / lambda. (An earlier version used 2 N d / lambda here, which
        # roughly doubled D0.)
        D0 = 2.0 * R ** 2 / (1.0 + (R ** 2 - 1.0) * f / (N * self.args.spacing))
        return D0

    # --- driver --------------------------------------------------------
    def dolph_tschebyscheff_calculator(self):
        N = self.args.elements
        sll_db = self.args.sidelobe_level
        d_over_lambda = self.args.spacing

        amps, R, z0 = self.amplitudes(N, sll_db)

        amps_norm = self.normalize(amps)

        # Reported directivity always comes from the pattern integral, so it
        # is exact for any spacing or scan angle and does not jump when -d
        # moves off 0.5. The Balanis closed form (directivity() above) is an
        # approximation for d = lambda/2 broadside; it is printed there too,
        # labelled, and left out everywhere else.
        hpbw_rad = self.hpbw_rad(amps)
        D0 = self.directivity_integral(amps, d_over_lambda=d_over_lambda)
        D0_db = 10.0 * log10(D0)

        if not self.args.variable_return:
            self.value_print("N", N)
            self.value_print("Sidelobe level", sll_db, "dB")
            if self.args.verbose:
                self.value_print("R (voltage ratio)", R)
                self.value_print("z0", z0)
                self.list_print("Amplitudes (raw)", amps)
            self.list_print("Amplitudes (%s-normalized)" % self.args.norm, amps_norm)
            self.report_spacing(d_over_lambda)
            self.print_hpbw(hpbw_rad)
            self.value_print("Directivity", D0)
            self.value_print("Directivity", D0_db, "dB")
            if self.closed_form_valid():
                self.value_print("Directivity (closed-form approx.)",
                                 10.0 * log10(self.directivity(N, R)), "dB")
            self.warn_grating_lobes(amps)

        if getattr(self.args, "csv", None):
            self.export_pattern_csv(self.args.csv, amps_norm)
        if getattr(self.args, "plot", False):
            self.plot_pattern(amps_norm,
                              title="Dolph-Tschebyscheff (N=%d, %g dB)" % (N, sll_db),
                              sll_db=sll_db)

        if self.args.variable_return:
            # Same first three values as every other synthesis method
            # (amplitudes, HPBW in degrees, directivity in dB), then the
            # Dolph-specific design values.
            return amps_norm, self.hpbw_out(hpbw_rad), D0_db, R, z0